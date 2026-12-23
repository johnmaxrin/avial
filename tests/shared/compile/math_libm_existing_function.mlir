// REQUIRES: tier0
// DHIR-CATEGORY: math-lowering
// A module that already has a function with the libm name (here declared, so
// an llvm.func by the time dhir-lower-math-to-libm runs) gets llvm.call to it.

// RUN: %dhir_opt %s --dhir-pipeline=lower-to-llvm -o %t.llvm.mlir
// RUN: mlir-translate --mlir-to-llvmir %t.llvm.mlir | FileCheck %s

// CHECK-LABEL: define {{.*}}@both(
// CHECK-COUNT-2: call float @erff(float
func.func private @erff(f32) -> f32
func.func @both(%x: f32) -> (f32, f32) {
  %0 = math.erf %x : f32
  %1 = func.call @erff(%x) : (f32) -> f32
  return %0, %1 : f32, f32
}
