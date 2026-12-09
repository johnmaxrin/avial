// REQUIRES: tier1, mpi
// DHIR-CATEGORY: broadcast-view (collapse_shape + subview + memref.copy after partitioned producer).
// RUN: %run_mpi %s --driver %S/view_copy_bcast_driver.c --np 4

func.func @view_copy_bcast(%a: memref<5x4xf32>, %b: memref<5x4xf32>,
                           %t1: memref<5x4xf32>, %t2: memref<5x4xf32>,
                           %c1: memref<20xf32>, %c2: memref<4x4xf32>,
                           %out: memref<4x4xf32>) {
  linalg.add ins(%a, %b : memref<5x4xf32>, memref<5x4xf32>) outs(%t1 : memref<5x4xf32>)
  linalg.add ins(%a, %t1 : memref<5x4xf32>, memref<5x4xf32>) outs(%t2 : memref<5x4xf32>)
  %col = memref.collapse_shape %t1 [[0, 1]] : memref<5x4xf32> into memref<20xf32>
  memref.copy %col, %c1 : memref<20xf32> to memref<20xf32>
  %sv = memref.subview %t2[1, 0] [4, 4] [1, 1] : memref<5x4xf32> to memref<4x4xf32, strided<[4, 1], offset: 4>>
  memref.copy %sv, %c2 : memref<4x4xf32, strided<[4, 1], offset: 4>> to memref<4x4xf32>
  linalg.add ins(%c2, %c2 : memref<4x4xf32>, memref<4x4xf32>) outs(%out : memref<4x4xf32>)
  return
}
