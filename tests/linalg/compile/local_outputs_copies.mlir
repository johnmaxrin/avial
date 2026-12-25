// REQUIRES: tier0
// DHIR-CATEGORY: linalg-partitioning (rows read through copies)
// Every node runs a memref.copy: it then has the rows of the copy that it had of the source, and what reads the copy
// decides whether it needs more. On a cluster without GPUs, each copies all rows. On one with GPUs, each copies only its
// own share (dhir.copy_rows: the first row of each node and the one after its last) if no node uses any others: on two
// nodes, below.
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --linalg-to-dhir --distribute-min-work=0 | FileCheck %s --implicit-check-not=copy_rows
// RUN: %dhir_opt %s %config_2_gpu --linalg-to-dhir --distribute-min-work=0 | FileCheck %s --check-prefix=GPU --implicit-check-not=copy_rows

// 2 rows of 4 are 8 elements of the merged view, which are the rows that the reader takes.
// GPU-LABEL: func.func @through_merged_view(
// GPU:         memref.copy {{.*}} {dhir.copy_rows = array<i64: 0, 16, 16, 32>}
// CHECK-LABEL: func.func @through_merged_view(
// CHECK-COUNT-4: localOutputs = array<i64: 0>
// CHECK:         memref.copy
// CHECK:         return
func.func @through_merged_view(%a: memref<8x4xf32>, %out: memref<32xf32>) {
  %t = memref.alloc() : memref<8x4xf32>
  %c = memref.alloc() : memref<32xf32>
  linalg.add ins(%a, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%t : memref<8x4xf32>)
  %v = memref.collapse_shape %t [[0, 1]] : memref<8x4xf32> into memref<32xf32>
  memref.copy %v, %c : memref<32xf32> to memref<32xf32>
  linalg.add ins(%c, %c : memref<32xf32>, memref<32xf32>) outs(%out : memref<32xf32>)
  return
}

// The copy is of rows 4 to 7, which two nodes wrote; all four read a row of it.
// GPU-LABEL: func.func @of_some_rows(
// GPU:         memref.copy {{.*}} {dhir.copy_rows = array<i64: 0, 2, 2, 4>}
// CHECK-LABEL: func.func @of_some_rows(
// CHECK-COUNT-4: needBroadcast = true
// CHECK:         memref.copy
// CHECK:         return
func.func @of_some_rows(%a: memref<8x4xf32>, %out: memref<4x4xf32>) {
  %t = memref.alloc() : memref<8x4xf32>
  %c = memref.alloc() : memref<4x4xf32>
  linalg.add ins(%a, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%t : memref<8x4xf32>)
  %v = memref.subview %t[4, 0] [4, 4] [1, 1] : memref<8x4xf32> to memref<4x4xf32, strided<[4, 1], offset: 16>>
  memref.copy %v, %c : memref<4x4xf32, strided<[4, 1], offset: 16>> to memref<4x4xf32>
  linalg.add ins(%c, %c : memref<4x4xf32>, memref<4x4xf32>) outs(%out : memref<4x4xf32>)
  return
}

// An unsplit op reads the copy on node 0, which needs all rows.
// GPU-LABEL: func.func @read_on_node_zero(
// GPU:         memref.copy
// CHECK-LABEL: func.func @read_on_node_zero(
// CHECK-COUNT-4: needBroadcast = false
// CHECK-NOT:     localOutputs
// CHECK:         memref.copy
// CHECK:         return
func.func @read_on_node_zero(%a: memref<8x4xf32>, %sum: memref<f32>) {
  %t = memref.alloc() : memref<8x4xf32>
  %c = memref.alloc() : memref<8x4xf32>
  linalg.add ins(%a, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%t : memref<8x4xf32>)
  memref.copy %t, %c : memref<8x4xf32> to memref<8x4xf32>
  linalg.reduce { arith.addf } ins(%c : memref<8x4xf32>) outs(%sum : memref<f32>) dimensions = [0, 1]
  return
}

// Copies into an argument must be right on every node.
// GPU-LABEL: func.func @into_argument(
// GPU:         memref.copy
// CHECK-LABEL: func.func @into_argument(
// CHECK-COUNT-4: needBroadcast = true
// CHECK:         memref.copy
// CHECK:         return
func.func @into_argument(%a: memref<8x4xf32>, %out: memref<8x4xf32>) {
  %t = memref.alloc() : memref<8x4xf32>
  linalg.add ins(%a, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%t : memref<8x4xf32>)
  memref.copy %t, %out : memref<8x4xf32> to memref<8x4xf32>
  return
}

// Chains are followed over 8 copies.
// GPU-LABEL: func.func @eight_copies(
// GPU-COUNT-8: memref.copy {{.*}} {dhir.copy_rows = array<i64: 0, 4, 4, 8>}
// CHECK-LABEL: func.func @eight_copies(
// CHECK-COUNT-4: localOutputs = array<i64: 0>
// CHECK:         memref.copy
// CHECK:         return
func.func @eight_copies(%a: memref<8x4xf32>, %out: memref<8x4xf32>) {
  %t0 = memref.alloc() : memref<8x4xf32>
  linalg.add ins(%a, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%t0 : memref<8x4xf32>)
  %t1 = memref.alloc() : memref<8x4xf32>
  memref.copy %t0, %t1 : memref<8x4xf32> to memref<8x4xf32>
  %t2 = memref.alloc() : memref<8x4xf32>
  memref.copy %t1, %t2 : memref<8x4xf32> to memref<8x4xf32>
  %t3 = memref.alloc() : memref<8x4xf32>
  memref.copy %t2, %t3 : memref<8x4xf32> to memref<8x4xf32>
  %t4 = memref.alloc() : memref<8x4xf32>
  memref.copy %t3, %t4 : memref<8x4xf32> to memref<8x4xf32>
  %t5 = memref.alloc() : memref<8x4xf32>
  memref.copy %t4, %t5 : memref<8x4xf32> to memref<8x4xf32>
  %t6 = memref.alloc() : memref<8x4xf32>
  memref.copy %t5, %t6 : memref<8x4xf32> to memref<8x4xf32>
  %t7 = memref.alloc() : memref<8x4xf32>
  memref.copy %t6, %t7 : memref<8x4xf32> to memref<8x4xf32>
  %t8 = memref.alloc() : memref<8x4xf32>
  memref.copy %t7, %t8 : memref<8x4xf32> to memref<8x4xf32>
  linalg.add ins(%t8, %t8 : memref<8x4xf32>, memref<8x4xf32>) outs(%out : memref<8x4xf32>)
  return
}

// Longer ones are taken to need all rows. From each copy, the last reader is near enough.
// GPU-LABEL: func.func @nine_copies(
// GPU-COUNT-9: memref.copy {{.*}} {dhir.copy_rows = array<i64: 0, 4, 4, 8>}
// CHECK-LABEL: func.func @nine_copies(
// CHECK-COUNT-4: needBroadcast = true
// CHECK:         memref.copy
// CHECK:         return
func.func @nine_copies(%a: memref<8x4xf32>, %out: memref<8x4xf32>) {
  %t0 = memref.alloc() : memref<8x4xf32>
  linalg.add ins(%a, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%t0 : memref<8x4xf32>)
  %t1 = memref.alloc() : memref<8x4xf32>
  memref.copy %t0, %t1 : memref<8x4xf32> to memref<8x4xf32>
  %t2 = memref.alloc() : memref<8x4xf32>
  memref.copy %t1, %t2 : memref<8x4xf32> to memref<8x4xf32>
  %t3 = memref.alloc() : memref<8x4xf32>
  memref.copy %t2, %t3 : memref<8x4xf32> to memref<8x4xf32>
  %t4 = memref.alloc() : memref<8x4xf32>
  memref.copy %t3, %t4 : memref<8x4xf32> to memref<8x4xf32>
  %t5 = memref.alloc() : memref<8x4xf32>
  memref.copy %t4, %t5 : memref<8x4xf32> to memref<8x4xf32>
  %t6 = memref.alloc() : memref<8x4xf32>
  memref.copy %t5, %t6 : memref<8x4xf32> to memref<8x4xf32>
  %t7 = memref.alloc() : memref<8x4xf32>
  memref.copy %t6, %t7 : memref<8x4xf32> to memref<8x4xf32>
  %t8 = memref.alloc() : memref<8x4xf32>
  memref.copy %t7, %t8 : memref<8x4xf32> to memref<8x4xf32>
  %t9 = memref.alloc() : memref<8x4xf32>
  memref.copy %t8, %t9 : memref<8x4xf32> to memref<8x4xf32>
  linalg.add ins(%t9, %t9 : memref<8x4xf32>, memref<8x4xf32>) outs(%out : memref<8x4xf32>)
  return
}

// Two buffers that are copied into each other: the search ends.
// GPU-LABEL: func.func @copied_in_a_circle(
// GPU:         return
// CHECK-LABEL: func.func @copied_in_a_circle(
// CHECK-COUNT-4: needBroadcast = true
// CHECK:         scf.for
// CHECK:         return
func.func @copied_in_a_circle(%a: memref<8x4xf32>, %out: memref<8x4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %t = memref.alloc() : memref<8x4xf32>
  %c = memref.alloc() : memref<8x4xf32>
  linalg.add ins(%a, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%t : memref<8x4xf32>)
  scf.for %i = %c0 to %c4 step %c1 {
    memref.copy %t, %c : memref<8x4xf32> to memref<8x4xf32>
    memref.copy %c, %t : memref<8x4xf32> to memref<8x4xf32>
  }
  linalg.add ins(%t, %t : memref<8x4xf32>, memref<8x4xf32>) outs(%out : memref<8x4xf32>)
  return
}

// Every node reads all rows of a matmul's right-hand side.
// GPU-LABEL: func.func @read_as_matrix(
// GPU:         memref.copy
// GPU:         return
// CHECK-LABEL: func.func @read_as_matrix(
// CHECK-COUNT-4: needBroadcast = true
// CHECK:         memref.copy
// CHECK:         return
func.func @read_as_matrix(%a: memref<8x8xf32>, %out: memref<8x8xf32>) {
  %t = memref.alloc() : memref<8x8xf32>
  %c = memref.alloc() : memref<8x8xf32>
  linalg.add ins(%a, %a : memref<8x8xf32>, memref<8x8xf32>) outs(%t : memref<8x8xf32>)
  memref.copy %t, %c : memref<8x8xf32> to memref<8x8xf32>
  linalg.matmul ins(%a, %c : memref<8x8xf32>, memref<8x8xf32>) outs(%out : memref<8x8xf32>)
  return
}

// The reader after the copy uses each node's own rows, but the one before it, on node 0, reads what the copy wrote in
// the iteration before.
// GPU-LABEL: func.func @read_in_the_next_iteration(
// GPU:         scf.for
// GPU:           memref.copy
// GPU:         return
// CHECK-LABEL: func.func @read_in_the_next_iteration(
// CHECK:         scf.for
// CHECK:           memref.copy
// CHECK:         return
func.func @read_in_the_next_iteration(%a: memref<8x4xf32>, %out: memref<8x4xf32>, %sum: memref<f32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %t = memref.alloc() : memref<8x4xf32>
  %c = memref.alloc() : memref<8x4xf32>
  linalg.add ins(%a, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%t : memref<8x4xf32>)
  linalg.add ins(%a, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%c : memref<8x4xf32>)
  scf.for %i = %c0 to %c4 step %c1 {
    linalg.reduce { arith.addf } ins(%c : memref<8x4xf32>) outs(%sum : memref<f32>) dimensions = [0, 1]
    memref.copy %t, %c : memref<8x4xf32> to memref<8x4xf32>
    linalg.add ins(%c, %c : memref<8x4xf32>, memref<8x4xf32>) outs(%out : memref<8x4xf32>)
  }
  return
}
