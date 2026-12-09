// REQUIRES: tier1, mpi
// DHIR-CATEGORY: pad-fill-copy-conv (exercises pure-init fill skip + staging memref.copy order).
// 5x3x8x8 padded to 5x3x10x10 * 4x3x3x3 -> 5x4x8x8.
// RUN: %run_mpi %s --driver %S/pad_conv2d_driver.c --np 4

func.func @pad_conv2d(%in: memref<5x3x8x8xf32>, %pad: memref<5x3x10x10xf32>,
                        %w: memref<4x3x3x3xf32>, %out: memref<5x4x8x8xf32>) {
  %zero = arith.constant 0.0 : f32
  linalg.fill ins(%zero : f32) outs(%pad : memref<5x3x10x10xf32>)
  %interior = memref.subview %pad[0, 0, 1, 1] [5, 3, 8, 8] [1, 1, 1, 1]
    : memref<5x3x10x10xf32> to memref<5x3x8x8xf32, strided<[300, 100, 10, 1], offset: 11>>
  memref.copy %in, %interior
    : memref<5x3x8x8xf32> to memref<5x3x8x8xf32, strided<[300, 100, 10, 1], offset: 11>>
  linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
    ins(%pad, %w : memref<5x3x10x10xf32>, memref<4x3x3x3xf32>)
    outs(%out : memref<5x4x8x8xf32>)
  return
}
