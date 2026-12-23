// REQUIRES: tier0
// DHIR-CATEGORY: math-lowering
// Math ops that libm has no function for are errors that say why.

// RUN: not %dhir_opt %s --split-input-file --dhir-lower-math-to-libm 2>&1 | FileCheck %s --implicit-check-not="see current operation"

// CHECK: error: cannot lower 'math.ipowi' on 'i32' to libm calls: libm only has float functions (convert-math-to-funcs lowers integer math)
func.func @ipowi(%a: i32) -> i32 {
  %0 = math.ipowi %a, %a : i32
  return %0 : i32
}

// -----

// CHECK: error: cannot lower 'math.erf' on 'tensor<4xf32>' to libm calls: bufferize it first
func.func @tensor(%a: tensor<4xf32>) -> tensor<4xf32> {
  %0 = math.erf %a : tensor<4xf32>
  return %0 : tensor<4xf32>
}
