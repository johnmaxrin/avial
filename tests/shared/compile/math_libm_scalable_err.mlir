// REQUIRES: tier0
// DHIR-CATEGORY: math-lowering
// The number of elements of a scalable vector is unknown, so it cannot be
// unrolled into libm calls.

// RUN: not %dhir_opt %s --dhir-pipeline=lower-to-llvm 2>&1 | FileCheck %s

// CHECK: error: cannot lower 'math.erf' on a scalable vector to libm calls

func.func @erf_scalable(%x: vector<[4]xf32>) -> vector<[4]xf32> {
  %0 = math.erf %x : vector<[4]xf32>
  return %0 : vector<[4]xf32>
}
