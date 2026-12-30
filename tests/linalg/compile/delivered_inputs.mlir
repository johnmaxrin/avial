// REQUIRES: tier0
// DHIR-CATEGORY: linalg-partitioning
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --linalg-to-dhir | FileCheck %s
// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --std-to-dhir -o %t.checkpoint
// RUN: %dhir_opt %t.checkpoint %config_4_cpu --dhir-to-mpi | FileCheck %s --check-prefix=MPI
// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=FORCED

// The transpose reads across batch owners. Once the complete product is on
// every rank, the transpose and its in-place consumer can run there together.
// No individual move would save the final publication of their private result.
// CHECK-LABEL: func.func @delivered_chain(
// CHECK-COUNT-2: partitioned = true
// CHECK-NOT: "dhir.task"
// CHECK: memref.copy
// MPI-LABEL: func.func @delivered_chain(
// MPI-NOT: call @dhir_comm_
// MPI: llvm.mlir.addressof @__dhir_node_counts_1536_1536_1536_1536
// MPI: call @dhir_comm_allgather(
// MPI-NOT: call @dhir_comm_
// MPI: memref.copy
// FORCED-LABEL: func.func @delivered_chain(
// FORCED: llvm.mlir.addressof @__dhir_node_counts_1536_1536_1536_1536
// FORCED: call @dhir_comm_allgather(
// FORCED: llvm.mlir.addressof @__dhir_node_counts_2048_2048_2048_0
// FORCED: call @dhir_comm_allgather(
// FORCED-NOT: call @dhir_comm_
// FORCED: memref.copy
func.func @delivered_chain(%x: memref<16x2x64xf32> {dhir.replicated}, %w: memref<16x64x192xf32> {dhir.replicated}, %out: memref<3x16x2x1x64xf32>) {
  %zero = arith.constant 0.0 : f32
  %product = memref.alloc() : memref<16x2x192xf32>
  linalg.fill ins(%zero : f32) outs(%product : memref<16x2x192xf32>)
  linalg.batch_matmul ins(%x, %w : memref<16x2x64xf32>, memref<16x64x192xf32>) outs(%product : memref<16x2x192xf32>)
  %view = memref.expand_shape %product [[0, 1], [2], [3, 4]] output_shape [1, 16, 2, 3, 64] : memref<16x2x192xf32> into memref<1x16x2x3x64xf32>
  %t = memref.alloc() : memref<3x16x2x1x64xf32>
  linalg.transpose ins(%view : memref<1x16x2x3x64xf32>) outs(%t : memref<3x16x2x1x64xf32>) permutation = [3, 1, 2, 0, 4]
  linalg.add ins(%t, %t : memref<3x16x2x1x64xf32>, memref<3x16x2x1x64xf32>) outs(%t : memref<3x16x2x1x64xf32>)
  memref.copy %t, %out : memref<3x16x2x1x64xf32> to memref<3x16x2x1x64xf32>
  memref.dealloc %t : memref<3x16x2x1x64xf32>
  memref.dealloc %product : memref<16x2x192xf32>
  return
}

// A same-owner read cannot license its own input gather, even if the output
// would cost more to send. Only the expanded result is published.
// CHECK-LABEL: func.func @owner_only(
// CHECK-COUNT-4: partitioned = true
// MPI-LABEL: func.func @owner_only(
// MPI-NOT: call @dhir_comm_
// MPI: llvm.mlir.addressof @__dhir_node_counts_2048_2048_2048_2048
// MPI: call @dhir_comm_allgather(
// MPI-NOT: call @dhir_comm_
// MPI: memref.copy
func.func @owner_only(%x: memref<64x128xf32> {dhir.replicated}, %w: memref<128x16xf32> {dhir.replicated}, %out: memref<64x16x8xf32>) {
  %zero = arith.constant 0.0 : f32
  %product = memref.alloc() : memref<64x16xf32>
  linalg.fill ins(%zero : f32) outs(%product : memref<64x16xf32>)
  linalg.matmul ins(%x, %w : memref<64x128xf32>, memref<128x16xf32>) outs(%product : memref<64x16xf32>)
  %t = memref.alloc() : memref<64x16x8xf32>
  linalg.broadcast ins(%product : memref<64x16xf32>) outs(%t : memref<64x16x8xf32>) dimensions = [2]
  memref.copy %t, %out : memref<64x16x8xf32> to memref<64x16x8xf32>
  memref.dealloc %t : memref<64x16x8xf32>
  memref.dealloc %product : memref<64x16xf32>
  return
}

// Replacing the private product with caller data ends the previous version.
// A task-only entry snapshot cannot justify running the transpose on all hosts.
// CHECK-LABEL: func.func @replaced_input(
// CHECK: memref.copy
// CHECK: "dhir.task"
// CHECK: memref.copy
func.func @replaced_input(%x: memref<64x128xf32> {dhir.replicated}, %w: memref<128x16xf32> {dhir.replicated}, %other: memref<64x16xf32>, %out: memref<16x64xf32>) {
  %zero = arith.constant 0.0 : f32
  %product = memref.alloc() : memref<64x16xf32>
  linalg.fill ins(%zero : f32) outs(%product : memref<64x16xf32>)
  linalg.matmul ins(%x, %w : memref<64x128xf32>, memref<128x16xf32>) outs(%product : memref<64x16xf32>)
  memref.copy %other, %product : memref<64x16xf32> to memref<64x16xf32>
  %t = memref.alloc() : memref<16x64xf32>
  linalg.transpose ins(%product : memref<64x16xf32>) outs(%t : memref<16x64xf32>) permutation = [1, 0]
  memref.copy %t, %out : memref<16x64xf32> to memref<16x64xf32>
  memref.dealloc %t : memref<16x64xf32>
  memref.dealloc %product : memref<64x16xf32>
  return
}

// Full delivery of the product cannot replace a task-only scalar snapshot.
// CHECK-LABEL: func.func @task_scalar(
// CHECK-COUNT-4: partitioned = true
// MPI-LABEL: func.func @task_scalar(
// MPI-DAG: call @dhir_comm_bcast(
// MPI-DAG: call @dhir_comm_allgather(
// MPI-DAG: call @dhir_comm_allgather(
// MPI: memref.copy
func.func @task_scalar(%x: memref<64x128xf32> {dhir.replicated}, %w: memref<128x16xf32> {dhir.replicated}, %alpha: f32, %out: memref<16x64xf32>) {
  %zero = arith.constant 0.0 : f32
  %product = memref.alloc() : memref<64x16xf32>
  linalg.fill ins(%zero : f32) outs(%product : memref<64x16xf32>)
  linalg.matmul ins(%x, %w : memref<64x128xf32>, memref<128x16xf32>) outs(%product : memref<64x16xf32>)
  %t = memref.alloc() : memref<16x64xf32>
  linalg.generic {indexing_maps = [affine_map<(i,j) -> (j,i)>, affine_map<(i,j) -> (i,j)>], iterator_types = ["parallel", "parallel"]}
      ins(%product : memref<64x16xf32>) outs(%t : memref<16x64xf32>) {
  ^bb0(%value: f32, %unused: f32):
    %scaled = arith.mulf %value, %alpha : f32
    linalg.yield %scaled : f32
  }
  memref.copy %t, %out : memref<16x64xf32> to memref<16x64xf32>
  memref.dealloc %t : memref<16x64xf32>
  memref.dealloc %product : memref<64x16xf32>
  return
}
