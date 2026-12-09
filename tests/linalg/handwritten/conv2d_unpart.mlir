// REQUIRES: tier1, mpi
// DHIR-CATEGORY: unpartitioned (N=1 hits dp < 0 fallback on rank 0).
// RUN: %run_mpi %s --driver %S/conv2d_unpart_driver.c --np 4

func.func @conv2d_unpart(%in: memref<1x3x8x8xf32>, %w: memref<4x3x3x3xf32>, %out: memref<1x4x6x6xf32>) {
  linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
    ins(%in, %w : memref<1x3x8x8xf32>, memref<4x3x3x3xf32>)
    outs(%out : memref<1x4x6x6xf32>)
  return
}
