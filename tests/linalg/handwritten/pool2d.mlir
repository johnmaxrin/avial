// REQUIRES: tier1, mpi
// DHIR-CATEGORY: max pooling (nchw, window 3x3, stride 2).
// 5x4x8x8 -> 5x4x3x3 (N=5 partitions across np=4, -inf fill + negative windows).
// RUN: %run_mpi %s --driver %S/pool2d_driver.c --np 4

func.func @pool2d(%in: memref<5x4x8x8xf32>, %window: memref<3x3xf32>, %out: memref<5x4x3x3xf32>) {
  %neginf = arith.constant 0xFF800000 : f32
  linalg.fill ins(%neginf : f32) outs(%out : memref<5x4x3x3xf32>)
  linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>}
    ins(%in, %window : memref<5x4x8x8xf32>, memref<3x3xf32>)
    outs(%out : memref<5x4x3x3xf32>)
  return
}
