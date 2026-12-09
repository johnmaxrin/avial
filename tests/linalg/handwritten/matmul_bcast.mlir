// REQUIRES: tier1, mpi
// DHIR-CATEGORY: broadcast (producer output consumed as RHS B by all 4 ranks).
// (5x3 * 3x4 -> 5x4) then (8x5 * 5x4 -> 8x4).
// RUN: %run_mpi %s --driver %S/matmul_bcast_driver.c --np 4

func.func @matmul_bcast(%a: memref<5x3xf32>, %b: memref<3x4xf32>, %t: memref<5x4xf32>,
                        %x: memref<8x5xf32>, %out: memref<8x4xf32>) {
  linalg.matmul ins(%a, %b : memref<5x3xf32>, memref<3x4xf32>) outs(%t : memref<5x4xf32>)
  linalg.matmul ins(%x, %t : memref<8x5xf32>, memref<5x4xf32>) outs(%out : memref<8x4xf32>)
  return
}
