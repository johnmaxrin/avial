// REQUIRES: tier0
// DHIR-CATEGORY: negative-check
// A function whose body has more than one block is rejected: dhir.schedule
// holds a single block, and the function's other blocks would be lost.

// RUN: %dhir_opt %s --convert-std-to-dhir --verify-diagnostics

// expected-error @below {{std-to-dhir cannot convert 'two_blocks', which has 2 blocks}}
func.func @two_blocks(%a: memref<4xf32>) {
  %c0 = arith.constant 0 : index
  %one = arith.constant 1.0 : f32
  cf.br ^bb1
^bb1:
  memref.store %one, %a[%c0] : memref<4xf32>
  return
}
