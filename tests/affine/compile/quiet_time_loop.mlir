// REQUIRES: tier0
// DHIR-CATEGORY: cli
// Compiling a time loop whose inner loops are all split prints nothing to stderr: remarks are for loops that are not
// split.
// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir | FileCheck %s
// RUN: %dhir_opt %s %config_4_cpu --mpi-impl=openmpi --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm -o /dev/null 2>&1 | count 0

// CHECK: "dhir.converge"
// CHECK-COUNT-2: "dhir.replicate"
// CHECK-NOT: "dhir.replicate"

func.func @jacobi(%a: memref<64xf32>, %b: memref<64xf32>) {
  affine.for %t = 0 to 10 {
    affine.for %i = 1 to 63 {
      %left = affine.load %a[%i - 1] : memref<64xf32>
      %right = affine.load %a[%i + 1] : memref<64xf32>
      %sum = arith.addf %left, %right : f32
      affine.store %sum, %b[%i] : memref<64xf32>
    }
    affine.for %i = 1 to 63 {
      %new = affine.load %b[%i] : memref<64xf32>
      affine.store %new, %a[%i] : memref<64xf32>
    }
  }
  return
}
