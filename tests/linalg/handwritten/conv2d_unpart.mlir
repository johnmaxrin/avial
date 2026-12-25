// REQUIRES: tier1, mpi
// DHIR-CATEGORY: unpartitioned (a batch of a size unknown at compile time is not split: rank 0 computes all of it).
// RUN: %run_mpi %s --driver %S/conv2d_unpart_driver.c --np 4

func.func @conv2d_unpart(%in: memref<?x3x8x8xf32>, %w: memref<4x3x3x3xf32>, %out: memref<?x4x6x6xf32>) {
  linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
    ins(%in, %w : memref<?x3x8x8xf32>, memref<4x3x3x3xf32>)
    outs(%out : memref<?x4x6x6xf32>)
  return
}
