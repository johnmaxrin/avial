// REQUIRES: tier1, mpi
// DHIR-CATEGORY: conv (nchw_fchw, stride 1); no padding.
// 5x3x8x8 * 4x3x3x3 -> 5x4x6x6 (N=5 partitions across np=4).
// RUN: %run_mpi %s --driver %S/conv2d_driver.c --np 4

func.func @conv2d(%in: memref<5x3x8x8xf32>, %w: memref<4x3x3x3xf32>, %out: memref<5x4x6x6xf32>) {
  linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
    ins(%in, %w : memref<5x3x8x8xf32>, memref<4x3x3x3xf32>)
    outs(%out : memref<5x4x6x6xf32>)
  return
}
