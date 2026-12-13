// REQUIRES: tier0
// DHIR-CATEGORY: math-lowering
// math.erf on vectors becomes one libm call per element, with nothing left that
// mlir-translate rejects.

// RUN: %dhir_opt %s --dhir-pipeline=lower-to-llvm -o %t.llvm.mlir
// RUN: mlir-translate --mlir-to-llvmir %t.llvm.mlir | FileCheck %s

// CHECK-LABEL: define {{.*}}@erf_1d(
// CHECK-COUNT-4: call float @erff(
// CHECK-NOT: call
// CHECK: ret
func.func @erf_1d(%x: vector<4xf32>) -> vector<4xf32> {
  %0 = math.erf %x : vector<4xf32>
  return %0 : vector<4xf32>
}

// CHECK-LABEL: define {{.*}}@erf_2d(
// CHECK-COUNT-6: call double @erf(
// CHECK-NOT: call
// CHECK: ret
func.func @erf_2d(%x: vector<2x3xf64>) -> vector<2x3xf64> {
  %0 = math.erf %x : vector<2x3xf64>
  return %0 : vector<2x3xf64>
}

// f16 goes through erff.
// CHECK-LABEL: define {{.*}}@erf_f16(
// CHECK-COUNT-4: call float @erff(
// CHECK-NOT: call
// CHECK: ret
func.func @erf_f16(%x: vector<4xf16>) -> vector<4xf16> {
  %0 = math.erf %x : vector<4xf16>
  return %0 : vector<4xf16>
}

// Math ops with an LLVM intrinsic are lowered by convert-to-llvm, before
// dhir-lower-math-to-libm runs, so they stay intrinsics.
// CHECK-LABEL: define {{.*}}@exp_kept(
// CHECK: call float @llvm.exp.f32(
// CHECK: call <4 x float> @llvm.exp.v4f32(
// CHECK-NOT: @expf
func.func @exp_kept(%x: f32, %v: vector<4xf32>) -> (f32, vector<4xf32>) {
  %0 = math.exp %x : f32
  %1 = math.exp %v : vector<4xf32>
  return %0, %1 : f32, vector<4xf32>
}
