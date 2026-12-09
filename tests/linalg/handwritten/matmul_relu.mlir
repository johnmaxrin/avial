// REQUIRES: tier2, mpi
// DHIR-CATEGORY: composed (matmul + elementwise relu)
// RUN: %run_mpi %s --driver %S/matmul_relu_driver.c --np 4

func.func @matmul_relu(%a: memref<5x3xf32>, %b: memref<3x4xf32>,
                       %tmp: memref<5x4xf32>, %out: memref<5x4xf32>) {
  %zero = arith.constant 0.0 : f32
  linalg.fill ins(%zero : f32) outs(%tmp : memref<5x4xf32>)
  linalg.matmul ins(%a, %b : memref<5x3xf32>, memref<3x4xf32>)
               outs(%tmp : memref<5x4xf32>)
  linalg.generic {
      indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%tmp : memref<5x4xf32>) outs(%out : memref<5x4xf32>) {
    ^bb0(%x: f32, %y: f32):
      %positive = arith.cmpf ogt, %x, %zero : f32
      %relu = arith.select %positive, %x, %zero : f32
      linalg.yield %relu : f32
  }
  return
}
