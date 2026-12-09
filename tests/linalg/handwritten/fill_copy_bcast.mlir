// REQUIRES: tier1, mpi
// DHIR-CATEGORY: fill-copy-broadcast (fill skipped as pure init so memref.copy sees initialized data on all ranks).
// RUN: %run_mpi %s --driver %S/fill_copy_bcast_driver.c --np 4

func.func @fill_copy_bcast(%x: memref<8x5xf32>, %src: memref<5x4xf32>, %b: memref<5x4xf32>, %out: memref<8x4xf32>) {
  %two = arith.constant 2.0 : f32
  linalg.fill ins(%two : f32) outs(%src : memref<5x4xf32>)
  memref.copy %src, %b : memref<5x4xf32> to memref<5x4xf32>
  linalg.matmul ins(%x, %b : memref<8x5xf32>, memref<5x4xf32>) outs(%out : memref<8x4xf32>)
  return
}
