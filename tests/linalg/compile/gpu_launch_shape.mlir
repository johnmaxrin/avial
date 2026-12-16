// REQUIRES: tier0
// DHIR-CATEGORY: gpu-kernels
// dhir-map-gpu-tasks tiles each GPU task's parallel loop nest into blocks of
// at most 256 threads before mapping it: the innermost dimensions get threads
// first (tile = next power of two of the trip count), more than three
// parallel dimensions are first collapsed into three (the outer ones fold),
// threads go innermost-first to x, y, z, and the dimension with the most tiles
// (or one whose count is only known at run time) goes to the grid's x (up to
// 2^31-1 blocks; y and z allow 65535).
// Reductions stay sequential in each thread.

// The launch sizes are constants once canonicalized.
// RUN: %dhir_opt %s %config_1_gpu --linalg-to-dhir --allow-gpu-nodes --std-to-dhir --dhir-to-mpi | %dhir_opt --canonicalize | FileCheck %s

// matmul 7x6 (k = 5 in each thread): 8 x 8 threads, one block.
// CHECK-LABEL: func.func @matmul(
// CHECK: gpu.launch_func @matmul_kernel::@matmul_kernel blocks in (%c1, %c1, %c1) threads in (%c8, %c8, %c1)
// CHECK-LABEL: func.func @add_small(
// CHECK: gpu.launch_func @add_small_kernel::@add_small_kernel blocks in (%c1, %c1, %c1) threads in (%c16, %c16, %c1)
// CHECK-LABEL: func.func @add_wide(
// CHECK: gpu.launch_func @add_wide_kernel::@add_wide_kernel blocks in (%c16, %c1, %c1) threads in (%c64, %c4, %c1)
// 70000 tiles of the outermost dimension go to the grid's x.
// CHECK-LABEL: func.func @add_huge(
// CHECK: gpu.launch_func @add_huge_kernel::@add_huge_kernel blocks in (%c70000, %c2, %c8) threads in (%c256, %c1, %c1)
// conv2d output 5x4x6x6: N and F collapse into 20 = 5 tiles of 4, the most
// tiles, so they go to the grid's x.
// CHECK-LABEL: func.func @conv(
// CHECK: gpu.launch_func @conv_kernel::@conv_kernel blocks in (%c5, %c1, %c1) threads in (%c8, %c8, %c4)
// CHECK-LABEL: func.func @pool(
// CHECK: gpu.launch_func @pool_kernel::@pool_kernel blocks in (%c2, %c1, %c1) threads in (%c4, %c4, %c16)
// Row max and argmax (two outputs), each row reduced by one thread.
// CHECK-LABEL: func.func @argmax(
// CHECK: gpu.launch_func @argmax_kernel::@argmax_kernel blocks in (%c1, %c1, %c1) threads in (%c8, %c1, %c1)
// The reduction is a loop in the kernel.
// CHECK-LABEL: gpu.module @argmax_kernel
// CHECK: llvm.br ^bb

func.func @matmul(%a: memref<7x5xf32>, %b: memref<5x6xf32>, %c: memref<7x6xf32>) {
  linalg.matmul ins(%a, %b : memref<7x5xf32>, memref<5x6xf32>) outs(%c : memref<7x6xf32>)
  return
}

func.func @add_small(%a: memref<16x16xf32>, %b: memref<16x16xf32>, %o: memref<16x16xf32>) {
  linalg.add ins(%a, %b : memref<16x16xf32>, memref<16x16xf32>) outs(%o : memref<16x16xf32>)
  return
}

func.func @add_wide(%a: memref<64x64xf32>, %b: memref<64x64xf32>, %o: memref<64x64xf32>) {
  linalg.add ins(%a, %b : memref<64x64xf32>, memref<64x64xf32>) outs(%o : memref<64x64xf32>)
  return
}

func.func @add_huge(%a: memref<70000x8x512xf32>, %b: memref<70000x8x512xf32>, %o: memref<70000x8x512xf32>) {
  linalg.add ins(%a, %b : memref<70000x8x512xf32>, memref<70000x8x512xf32>) outs(%o : memref<70000x8x512xf32>)
  return
}

func.func @conv(%in: memref<5x3x8x8xf32>, %w: memref<4x3x3x3xf32>, %out: memref<5x4x6x6xf32>) {
  linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
    ins(%in, %w : memref<5x3x8x8xf32>, memref<4x3x3x3xf32>) outs(%out : memref<5x4x6x6xf32>)
  return
}

func.func @pool(%in: memref<5x4x8x8xf32>, %window: memref<3x3xf32>, %out: memref<5x4x3x3xf32>) {
  linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>}
    ins(%in, %window : memref<5x4x8x8xf32>, memref<3x3xf32>) outs(%out : memref<5x4x3x3xf32>)
  return
}

#in = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>
func.func @argmax(%x: memref<6x8xf32>, %vals: memref<6xf32>, %idx: memref<6xi64>) {
  linalg.generic {indexing_maps = [#in, #row, #row], iterator_types = ["parallel", "reduction"]}
      ins(%x : memref<6x8xf32>) outs(%vals, %idx : memref<6xf32>, memref<6xi64>) {
  ^bb0(%in: f32, %v: f32, %i: i64):
    %j = linalg.index 1 : index
    %j64 = arith.index_cast %j : index to i64
    %gt = arith.cmpf ogt, %in, %v : f32
    %nv = arith.select %gt, %in, %v : f32
    %ni = arith.select %gt, %j64, %i : i64
    linalg.yield %nv, %ni : f32, i64
  }
  return
}
