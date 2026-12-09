// REQUIRES: tier1, mpi
// DHIR-CATEGORY: idle-ranks (N < nodes: 2x3 * 3x4 -> 2x4 over np=4 leaves ranks 2 and 3 idle).
// RUN: %run_mpi %s --driver %S/matmul_small_driver.c --np 4

func.func @matmul_small(%a: memref<2x3xf32>, %b: memref<3x4xf32>, %c: memref<2x4xf32>) {
  linalg.matmul ins(%a, %b : memref<2x3xf32>, memref<3x4xf32>) outs(%c : memref<2x4xf32>)
  return
}
