// REQUIRES: tier1, mpi, libdevice || config-kind-cpu
// DHIR-CATEGORY: math-lowering (math.erf has no LLVM intrinsic: lowered to libm's erff).
// RUN: %run_mpi %s --driver %S/math_erf_driver.c --np 4

#id = affine_map<(i, j) -> (i, j)>

// GELU's erf form: y = 0.5 * x * (1 + erf(x / sqrt(2))).
func.func @gelu_erf(%in: memref<5x4xf32>, %out: memref<5x4xf32>) {
  %half = arith.constant 0.5 : f32
  %one = arith.constant 1.0 : f32
  %rsqrt2 = arith.constant 0.70710678 : f32
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%in : memref<5x4xf32>) outs(%out : memref<5x4xf32>) {
  ^bb0(%x: f32, %y: f32):
    %s = arith.mulf %x, %rsqrt2 : f32
    %e = math.erf %s : f32
    %p = arith.addf %e, %one : f32
    %h = arith.mulf %x, %half : f32
    %r = arith.mulf %h, %p : f32
    linalg.yield %r : f32
  }
  return
}
