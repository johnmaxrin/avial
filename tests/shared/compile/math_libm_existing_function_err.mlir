// REQUIRES: tier0
// DHIR-CATEGORY: math-lowering
// A function with the libm name but another type is an error, not a call that
// fails to verify.

// RUN: not %dhir_opt %s --dhir-pipeline=lower-to-llvm -o /dev/null 2>&1 | FileCheck %s --implicit-check-not="see current operation"

// CHECK: error: cannot call libm's 'erff' for a math op: the module defines it with type '!llvm.func<f64 (f64)>'
func.func private @erff(f64) -> f64
func.func @mismatch(%x: f32) -> f32 {
  %0 = math.erf %x : f32
  return %0 : f32
}
