// REQUIRES: tier1, mpi
// DHIR-CATEGORY: parallel-outer + reduction-inner
// 7x5 * 5x6: no dim divisible by np=4.
// RUN: %run_mpi %s --driver %S/matmul_odd_driver.c --np 4

func.func @matmul_odd(%A: memref<7x5xf32>, %B: memref<5x6xf32>, %C: memref<7x6xf32>) {
  linalg.matmul ins(%A, %B : memref<7x5xf32>, memref<5x6xf32>) outs(%C : memref<7x6xf32>)
  return
}
