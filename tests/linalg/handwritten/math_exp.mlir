// REQUIRES: tier1, mpi, libdevice || config-kind-cpu
// DHIR-CATEGORY: math-lowering (math.exp in a partitioned generic).
// RUN: %run_mpi %s --driver %S/math_exp_driver.c --np 4

#id = affine_map<(i, j) -> (i, j)>

func.func @math_exp(%in: memref<5x4xf32>, %out: memref<5x4xf32>) {
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%in : memref<5x4xf32>) outs(%out : memref<5x4xf32>) {
  ^bb0(%x: f32, %y: f32):
    %e = math.exp %x : f32
    linalg.yield %e : f32
  }
  return
}
