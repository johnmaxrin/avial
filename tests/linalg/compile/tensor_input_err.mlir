// REQUIRES: tier0
// DHIR-CATEGORY: negative-check
// Unbufferized tensor linalg ops must fail cleanly with a diagnostic rather than crashing.
// RUN: not %dhir_opt %s %config_4_cpu --linalg-to-dhir 2>&1 | FileCheck %s

// CHECK: error: linalg-to-dhir requires bufferized (memref) linalg ops
func.func @tensor_input(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %r = linalg.add ins(%a, %a : tensor<4xf32>, tensor<4xf32>) outs(%b : tensor<4xf32>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}
