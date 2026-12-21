// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// A loop nest whose dependences cannot be analysed is an error, instead of an
// exit with status 0 and no output.

// RUN: not %dhir_opt %s --dhir-attach-topology=config=%config_4_cpu --convert-affine-to-dhir -o %t.out 2>&1 | FileCheck %s
// RUN: not %dhir_opt %s %config_4_cpu --affine-to-dhir --std-to-dhir 2>&1 | FileCheck %s

// CHECK: error: affine-to-dhir: the dependence analysis of this loop nest failed

func.func @f(%A: memref<16xf32>, %n: index) {
  affine.for %i = 0 to 16 {
    %v = affine.load %A[%i mod symbol(%n)] : memref<16xf32>
    affine.store %v, %A[%i] : memref<16xf32>
  }
  return
}
