// REQUIRES: tier1, mpi
// DHIR-CATEGORY: cost-weighted (N=10 over costs [0.25, 0.90, 1.5, 0.55] -> [6, 2, 0, 2]; relies on rank i <-> node i on homogeneous hosts).
// RUN: %run_mpi %s --driver %S/matmul_cost_driver.c --np 4 --config %config_4_costs

func.func @matmul_cost(%a: memref<10x3xf32>, %b: memref<3x4xf32>, %c: memref<10x4xf32>) {
  linalg.matmul ins(%a, %b : memref<10x3xf32>, memref<3x4xf32>) outs(%c : memref<10x4xf32>)
  return
}
