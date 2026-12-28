// REQUIRES: tier0
// DHIR-CATEGORY: linalg-partitioning (rows read through copies)
// For merged, offset and forwarded GPU copies, reconstruct the row cuts
// from the actual consumer views after task formation and bytecode replay.
// A serial reader, escaping destination or loop keeps its full copy.
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s

// RUN: %dhir_opt %s %config_2_gpu --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --emit-bytecode -o %t.bc
// RUN: %dhir_opt %t.bc --pass-pipeline='builtin.module(dhir-pipeline{dhir-to-mpi print-ownership})' > %t.ir 2> %t.trace
// RUN: FileCheck %s --check-prefix=GPU < %t.ir
// RUN: FileCheck %s --check-prefix=CUT --implicit-check-not='owner-local memref.copy' --implicit-check-not='private memref.copy on node 0' < %t.trace

// Each rank owns four rows of four elements, or sixteen merged rows.
// CUT: owner-local memref.copy {{.*}} node=0 axis=0 [0,16)
// CUT: owner-local memref.copy {{.*}} node=1 axis=0 [16,32)
// GPU-LABEL: func.func @through_merged_view(
// GPU-NOT: call @dhir_comm_{{(all)?gather}}(
// GPU-COUNT-2: call @dhir_gpu_copy(
// GPU-NOT: call @dhir_gpu_copy(
// GPU: return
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

// At P2, node 1 wrote all of rows 4 to 7. Node 0 needs the first two
// copied rows, so a gather must precede the partial copies.
// CUT: owner-local memref.copy {{.*}} node=0 axis=0 [0,2)
// CUT: owner-local memref.copy {{.*}} node=1 axis=0 [2,4)
// GPU-LABEL: func.func @of_some_rows(
// GPU: call @dhir_comm_gather(
// GPU-COUNT-2: call @dhir_gpu_copy(
// GPU-NOT: call @dhir_gpu_copy(
// GPU: return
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

// A single GPU reader gathers the private source to node 0. The CPU
// schedule retains its original copy on every rank.
// CUT: private memref.copy on node 0
// GPU-LABEL: func.func @read_on_node_zero(
// GPU-NOT: call @dhir_comm_allgather(
// GPU: call @dhir_comm_gather(
// GPU: call @dhir_gpu_copy(
// GPU-NOT: call @dhir_gpu_copy(
// GPU: return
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

// The same reduction has a second observer. Copying the private value to a
// caller buffer after the reduction requires it to be current on every rank.
// GPU-LABEL: func.func @also_observed_on_exit(
// GPU: call @dhir_comm_allgather(
// GPU: call @dhir_gpu_copy(
// GPU: gpu.launch_func
// GPU: call @dhir_gpu_copy(
// GPU: return
// CHECK-LABEL: func.func @also_observed_on_exit(
// CHECK: call @dhir_comm_allgather(
// CHECK: memref.copy
// CHECK: memref.copy {{.*}}, %arg2
// CHECK: return
func.func @also_observed_on_exit(%a: memref<8x4xf32>, %sum: memref<f32>, %visible: memref<8x4xf32>) {
  %t = memref.alloc() : memref<8x4xf32>
  %c = memref.alloc() : memref<8x4xf32>
  linalg.add ins(%a, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%t : memref<8x4xf32>)
  memref.copy %t, %c : memref<8x4xf32> to memref<8x4xf32>
  linalg.reduce { arith.addf } ins(%c : memref<8x4xf32>) outs(%sum : memref<f32>) dimensions = [0, 1]
  memref.copy %c, %visible : memref<8x4xf32> to memref<8x4xf32>
  return
}

// Copies into an argument must be right on every node. A stale copy hint
// in a checkpoint cannot authorize a partially initialized result.
// GPU-LABEL: func.func @into_argument(
// GPU: call @dhir_comm_allgather(
// GPU: call @dhir_gpu_copy(
// GPU-NOT: call @dhir_gpu_copy(
// GPU: return
// CHECK-LABEL: func.func @into_argument(
// CHECK:         call @dhir_comm_allgather(
// CHECK:         memref.copy
// CHECK:         return
func.func @into_argument(%a: memref<8x4xf32>, %out: memref<8x4xf32>) {
  %t = memref.alloc() : memref<8x4xf32>
  linalg.add ins(%a, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%t : memref<8x4xf32>)
  memref.copy %t, %out {dhir.copy_rows = array<i64: 0, 4, 4, 8>} : memref<8x4xf32> to memref<8x4xf32>
  return
}

// The first copy determines the demand independently of chain length.
// CUT-COUNT-16: owner-local memref.copy {{.*}} axis=0 {{\[(0,4|4,8)\)}}
// GPU-LABEL: func.func @eight_copies(
// GPU-NOT: call @dhir_comm_{{(all)?gather}}(
// GPU-COUNT-16: call @dhir_gpu_copy(
// GPU-NOT: call @dhir_gpu_copy(
// GPU: return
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
// CUT-COUNT-18: owner-local memref.copy {{.*}} axis=0 {{\[(0,4|4,8)\)}}
// GPU-LABEL: func.func @nine_copies(
// GPU-NOT: call @dhir_comm_{{(all)?gather}}(
// GPU-COUNT-18: call @dhir_gpu_copy(
// GPU-NOT: call @dhir_gpu_copy(
// GPU: return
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
// GPU-LABEL: func.func @copied_in_a_circle(
// GPU: scf.for
// GPU-COUNT-2: memref.copy
// GPU: return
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

// Every node reads all rows of a matmul's right-hand side.
// GPU-LABEL: func.func @read_as_matrix(
// GPU:         call @dhir_comm_allgather(
// GPU:         call @dhir_gpu_copy(
// GPU:         return
// CHECK-LABEL: func.func @read_as_matrix(
// CHECK:         call @dhir_comm_allgather(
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
// GPU:           call @dhir_gpu_copy(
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
