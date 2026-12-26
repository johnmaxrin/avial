// REQUIRES: tier0
// DHIR-CATEGORY: linalg-partitioning (rows read through copies)
// Serial copies read the whole source on every rank. Downstream row ownership
// cannot remove that observation, even through views or a chain of copies.
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s

// A merged view with matching owner rows still has a serial reader.
// CHECK-LABEL: func.func @through_merged_view(
// CHECK:         call @dhir_comm_allgather(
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
// CHECK-LABEL: func.func @of_some_rows(
// CHECK:         call @dhir_comm_allgather(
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

// An unsplit consumer needs only node 0, but the copy runs everywhere.
// CHECK-LABEL: func.func @read_on_node_zero(
// CHECK:         call @dhir_comm_allgather(
// CHECK-NOT:     call @dhir_comm_allgather(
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
// CHECK-LABEL: func.func @into_argument(
// CHECK:         call @dhir_comm_allgather(
// CHECK:         memref.copy
// CHECK:         return
func.func @into_argument(%a: memref<8x4xf32>, %out: memref<8x4xf32>) {
  %t = memref.alloc() : memref<8x4xf32>
  linalg.add ins(%a, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%t : memref<8x4xf32>)
  memref.copy %t, %out : memref<8x4xf32> to memref<8x4xf32>
  return
}

// The first copy determines the demand independently of chain length.
// CHECK-LABEL: func.func @eight_copies(
// CHECK:         call @dhir_comm_allgather(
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

// Extending the chain does not change demand.
// CHECK-LABEL: func.func @nine_copies(
// CHECK:         call @dhir_comm_allgather(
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
// CHECK-LABEL: func.func @copied_in_a_circle(
// CHECK:         call @dhir_comm_allgather(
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
