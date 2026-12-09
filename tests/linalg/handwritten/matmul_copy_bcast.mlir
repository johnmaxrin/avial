// REQUIRES: tier1, mpi
// DHIR-CATEGORY: broadcast (producer -> memref.copy -> consumer matmul RHS; checks every rank's copy).
// RUN: %run_mpi %s --driver %S/matmul_copy_bcast_driver.c --np 4

func.func @matmul_copy_bcast(%a: memref<5x3xf32>, %b: memref<3x4xf32>, %t: memref<5x4xf32>,
                             %bc: memref<5x4xf32>, %x: memref<8x5xf32>, %out: memref<8x4xf32>) {
  linalg.matmul ins(%a, %b : memref<5x3xf32>, memref<3x4xf32>) outs(%t : memref<5x4xf32>)
  memref.copy %t, %bc : memref<5x4xf32> to memref<5x4xf32>
  linalg.matmul ins(%x, %bc : memref<8x5xf32>, memref<5x4xf32>) outs(%out : memref<8x4xf32>)
  return
}
