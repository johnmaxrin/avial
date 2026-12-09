// REQUIRES: tier1, mpi
// DHIR-CATEGORY: index-rebase (linalg.index along sliced dim 0 must rebase per chunk).
// RUN: %run_mpi %s --driver %S/linalg_index_driver.c --np 4

#id = affine_map<(i, j) -> (i, j)>

func.func @linalg_index(%in: memref<5x4xf32>, %out: memref<5x4xf32>) {
  %ten = arith.constant 10 : index
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%in : memref<5x4xf32>) outs(%out : memref<5x4xf32>) {
  ^bb0(%x: f32, %y: f32):
    %i = linalg.index 0 : index
    %j = linalg.index 1 : index
    %t = arith.muli %i, %ten : index
    %ij = arith.addi %t, %j : index
    %i32 = arith.index_cast %ij : index to i32
    %f = arith.sitofp %i32 : i32 to f32
    %sum = arith.addf %x, %f : f32
    linalg.yield %sum : f32
  }
  return
}
