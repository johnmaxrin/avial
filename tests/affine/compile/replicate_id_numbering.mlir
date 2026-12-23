// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// Tasks with one repId run in parallel, so affine-to-dhir must not reuse the ID of a dhir.replicate the input has.
// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir | FileCheck %s

// CHECK: replicateID = 1 : i64
// CHECK: replicateID = 2 : i64
// CHECK-NOT: replicateID
func.func @f(%a: memref<8xf32>, %b: memref<8xf32>, %c: memref<8xf32>) {
  "dhir.replicate"(%a, %b) <{operandSegmentSizes = array<i32: 1, 1>}> ({
    affine.for %i = 0 to 8 {
      %x = affine.load %a[%i] : memref<8xf32>
      affine.store %x, %b[%i] : memref<8xf32>
    }
    "dhir.yield"() : () -> ()
  }) {replicateID = 1 : i64} : (memref<8xf32>, memref<8xf32>) -> ()
  affine.for %i = 0 to 8 {
    %x = affine.load %b[7 - %i] : memref<8xf32>
    affine.store %x, %c[%i] : memref<8xf32>
  }
  return
}
