// REQUIRES: tier0
// DHIR-CATEGORY: mpi-lowering
// The nodes' rows of a view with gaps (4 of the 8 columns of %out) are each
// contiguous, but together they are not: each row moves by itself. Before,
// dhir-to-mpi merged them and then rejected the merged region.
// RUN: split-file %s %t
// RUN: %dhir_opt %t/rows.mlir %configs/system_config_3_cpu.json --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s
// RUN: %dhir_opt %t/one_node.mlir %configs/system_config_1_cpu.json --linalg-to-dhir --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=ONE --implicit-check-not=dhir_comm --implicit-check-not="mpi.{{send|recv}}"

// CHECK-LABEL: func.func @cols(
// CHECK-NOT:     call @dhir_comm
// CHECK:         mpi.recv({{.*}} : memref<1x4xf32, strided<[8, 1], offset: 8>>
// CHECK:         mpi.send({{.*}} : memref<1x4xf32, strided<[8, 1], offset: 8>>
// CHECK:         mpi.recv({{.*}} : memref<1x4xf32, strided<[8, 1], offset: 16>>
// CHECK:         mpi.send({{.*}} : memref<1x4xf32, strided<[8, 1], offset: 16>>
// CHECK-NOT:     {{call @dhir_comm|mpi.(send|recv)}}
// CHECK:         mpi.barrier

// The matmul reads all of the view on every node.
// CHECK-LABEL: func.func @cols_everywhere(
// CHECK:         memref.extract_aligned_pointer_as_index %{{.*}} : memref<1x4xf32, strided<[8, 1]>>
// CHECK:         call @dhir_comm_bcast(
// CHECK:         memref.extract_aligned_pointer_as_index %{{.*}} : memref<1x4xf32, strided<[8, 1], offset: 8>>
// CHECK:         call @dhir_comm_bcast(
// CHECK:         memref.extract_aligned_pointer_as_index %{{.*}} : memref<1x4xf32, strided<[8, 1], offset: 16>>
// CHECK:         call @dhir_comm_bcast(
// CHECK-NOT:     {{call @dhir_comm|mpi.(send|recv)}}
// CHECK:         arith.mulf
// CHECK:         call @dhir_comm_gather(

// Whether the view has gaps is only known at run time: the rows need no check
// one by one.
// CHECK-LABEL: func.func @dynamic_stride(
// CHECK-NOT:     call @dhir_comm
// CHECK-COUNT-2: mpi.send({{.*}} : memref<1x4xf32, strided<[?, 1], offset: ?>>
// CHECK-NOT:     {{call @dhir_comm|mpi.(send|recv)}}
// CHECK:         mpi.barrier

// Each row fits an MPI count, all three do not.
// CHECK-LABEL: func.func @large_rows(
// CHECK-NOT:     call @dhir_comm
// CHECK-COUNT-2: mpi.send({{.*}} : memref<1x1073741824xi8,
// CHECK-NOT:     {{call @dhir_comm|mpi.(send|recv)}}
// CHECK:         mpi.barrier

// Regions that are not sent can have gaps and any size.
// ONE-LABEL: func.func @cols(
// ONE:         mpi.barrier
// ONE-LABEL: func.func @large(
// ONE:         mpi.barrier

//--- rows.mlir
func.func @cols(%a: memref<3x4xf32> {dhir.replicated}, %out: memref<3x8xf32>) {
  %v = memref.subview %out[0, 0] [3, 4] [1, 1] : memref<3x8xf32> to memref<3x4xf32, strided<[8, 1]>>
  linalg.add ins(%a, %a : memref<3x4xf32>, memref<3x4xf32>) outs(%v : memref<3x4xf32, strided<[8, 1]>>)
  return
}
func.func @cols_everywhere(%a: memref<3x4xf32> {dhir.replicated}, %m: memref<3x3xf32> {dhir.replicated}, %out: memref<3x8xf32>, %p: memref<3x4xf32> {dhir.replicated}) {
  %v = memref.subview %out[0, 0] [3, 4] [1, 1] : memref<3x8xf32> to memref<3x4xf32, strided<[8, 1]>>
  linalg.add ins(%a, %a : memref<3x4xf32>, memref<3x4xf32>) outs(%v : memref<3x4xf32, strided<[8, 1]>>)
  linalg.matmul ins(%m, %v : memref<3x3xf32>, memref<3x4xf32, strided<[8, 1]>>) outs(%p : memref<3x4xf32>)
  return
}
func.func @dynamic_stride(%a: memref<3x4xf32> {dhir.replicated}, %v: memref<3x4xf32, strided<[?, 1]>>) {
  linalg.add ins(%a, %a : memref<3x4xf32>, memref<3x4xf32>) outs(%v : memref<3x4xf32, strided<[?, 1]>>)
  return
}
func.func @large_rows(%a: memref<3x1073741824xi8> {dhir.replicated}, %o: memref<3x1073741824xi8>) {
  linalg.add ins(%a, %a : memref<3x1073741824xi8>, memref<3x1073741824xi8>) outs(%o : memref<3x1073741824xi8>)
  return
}

//--- one_node.mlir
func.func @cols(%a: memref<2x4xf32> {dhir.replicated}, %out: memref<2x8xf32>) {
  %v = memref.subview %out[0, 0] [2, 4] [1, 1] : memref<2x8xf32> to memref<2x4xf32, strided<[8, 1]>>
  linalg.add ins(%a, %a : memref<2x4xf32>, memref<2x4xf32>) outs(%v : memref<2x4xf32, strided<[8, 1]>>)
  return
}
func.func @large(%a: memref<3x2147483648xi8>, %o: memref<3x2147483648xi8>) {
  linalg.add ins(%a, %a : memref<3x2147483648xi8>, memref<3x2147483648xi8>) outs(%o : memref<3x2147483648xi8>)
  return
}
