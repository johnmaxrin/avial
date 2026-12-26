// REQUIRES: tier0
// DHIR-CATEGORY: memory
// dhir-bufferize turns results into out-params and frees every buffer it
// allocates; the frees survive DHIR's lowering, and DHIR's own rank-node maps
// live on the stack.
// RUN: %dhir_opt %s --dhir-bufferize | FileCheck %s --check-prefix=BUF
// RUN: %dhir_opt %s --dhir-bufferize --dhir-attach-topology=config=%config_4_cpu --dhir-pipeline="linalg-to-dhir distribute-min-work=0 std-to-dhir dhir-to-mpi emit-mpi-init=false" | FileCheck %s --check-prefix=MPI
// RUN: %dhir_opt %s --dhir-bufferize --dhir-attach-topology="config=%config_4_cpu mpi-impl=openmpi" --dhir-pipeline="linalg-to-dhir distribute-min-work=0 std-to-dhir dhir-to-mpi emit-mpi-init=false lower-to-llvm" | FileCheck %s --check-prefix=LLVM

// BUF-LABEL: func.func @mm_relu(
// BUF-SAME:      %{{.*}}: memref<16x16xf32{{.*}}> {dhir.replicated}, %{{.*}}: memref<16x16xf32{{.*}}> {dhir.replicated}, %[[OUT:[^:]*]]: memref<16x16xf32>) {
// BUF:         %[[MM:.*]] = memref.alloc()
// BUF:         %[[RELU:.*]] = memref.alloc()
// BUF:         memref.copy %[[RELU]], %[[OUT]]
// BUF-DAG:     memref.dealloc %[[MM]]
// BUF-DAG:     memref.dealloc %[[RELU]]
// BUF:         return

// The frees come after the result's last use: the broadcast that fills it
// and the copy into the out-param.
// MPI-COUNT-2: memref.alloca() : memref<4xi32>
// MPI-NOT:     memref.alloc() : memref<4xi32>
// MPI:         %[[MM2:[a-z_0-9]+]] = memref.alloc() {{.*}}: memref<16x16xf32>
// MPI-NOT:     {{memref.alloc\(|memref.dealloc|call @dhir_comm}}
// MPI:         %[[RELU2:[a-z_0-9]+]] = memref.alloc() {{.*}}: memref<16x16xf32>
// MPI-NOT:     memref.dealloc
// MPI:         call @dhir_comm_allgather(
// MPI-NEXT:    memref.dealloc %[[MM2]]
// MPI-NEXT:    memref.copy %[[RELU2]], %arg2
// MPI-NEXT:    memref.dealloc %[[RELU2]]
// MPI-NOT:     {{memref.dealloc|call|mpi\.(send|recv)}}
// MPI:         mpi.barrier

// LLVM-LABEL:  llvm.func @mm_relu(
// LLVM-COUNT-2: llvm.call @malloc
// LLVM-NOT:    llvm.call @malloc
// LLVM-COUNT-2: llvm.call @free
// LLVM-NOT:    llvm.call @free

#id = affine_map<(i, j) -> (i, j)>

func.func @mm_relu(%a: tensor<16x16xf32> {dhir.replicated}, %b: tensor<16x16xf32> {dhir.replicated}) -> tensor<16x16xf32> {
  %zero = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<16x16xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e : tensor<16x16xf32>) -> tensor<16x16xf32>
  %mm = linalg.matmul ins(%a, %b : tensor<16x16xf32>, tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
  %e2 = tensor.empty() : tensor<16x16xf32>
  %relu = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%mm : tensor<16x16xf32>) outs(%e2 : tensor<16x16xf32>) {
  ^bb0(%x: f32, %y: f32):
    %m = arith.maximumf %x, %zero : f32
    linalg.yield %m : f32
  } -> tensor<16x16xf32>
  return %relu : tensor<16x16xf32>
}
