// REQUIRES: tier0
// DHIR-CATEGORY: math-lowering
// dhir-lower-math-to-libm rewrites the math ops and nothing else: the
// llvm.getelementptr that upstream's convert-math-to-libm folds to a constant
// index is left alone.

// RUN: %dhir_opt %s --dhir-lower-math-to-libm | FileCheck %s

// CHECK-LABEL: func.func @f32_and_f64(
// CHECK: llvm.getelementptr %{{.*}}[%{{.*}}] : (!llvm.ptr, i64)
// CHECK: call @erff(
// CHECK: call @erf(
func.func @f32_and_f64(%p: !llvm.ptr, %x: f32, %y: f64) -> (!llvm.ptr, f32, f64) {
  %c16 = llvm.mlir.constant(16 : i64) : i64
  %g = llvm.getelementptr %p[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  %0 = math.erf %x : f32
  %1 = math.erf %y : f64
  return %g, %0, %1 : !llvm.ptr, f32, f64
}
