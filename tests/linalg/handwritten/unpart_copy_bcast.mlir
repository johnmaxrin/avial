// REQUIRES: tier1, mpi
// DHIR-CATEGORY: broadcast-unpartitioned (unpartitioned producer -> copy -> consumer).
// The size of the transpose's output is hidden from the compiler, which therefore does not split the op.
// RUN: %run_mpi %s --driver %S/unpart_copy_bcast_driver.c --np 4

#id = affine_map<(i, j) -> (i, j)>
#tr = affine_map<(i, j) -> (j, i)>

func.func @unpart_copy_bcast(%in: memref<4x4xf32>, %t: memref<4x4xf32>,
                             %b: memref<4x4xf32>, %out: memref<4x4xf32>) {
  %rows = memref.cast %t : memref<4x4xf32> to memref<?x4xf32>
  linalg.generic {indexing_maps = [#id, #tr], iterator_types = ["parallel", "parallel"]}
      ins(%in : memref<4x4xf32>) outs(%rows : memref<?x4xf32>) {
  ^bb0(%x: f32, %y: f32):
    linalg.yield %x : f32
  }
  memref.copy %t, %b : memref<4x4xf32> to memref<4x4xf32>
  linalg.add ins(%b, %b : memref<4x4xf32>, memref<4x4xf32>) outs(%out : memref<4x4xf32>)
  return
}
