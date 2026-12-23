// REQUIRES: tier0
// DHIR-CATEGORY: negative-check
// dhir-lower-replicate copies a replicate's "replicateID" into its tasks'
// repId, so it must be what dhir.task's verifier accepts there: an index or a
// signless integer of 2 to 64 bits. Before, a ui32 replicateID made tasks
// that failed verification after the pass, and an attribute that was not an
// integer was silently taken as 0.
// RUN: split-file %s %t
// RUN: %dhir_opt %t/bad.mlir %config_4_cpu --lower-replicate --split-input-file --verify-diagnostics
// RUN: %dhir_opt %t/good.mlir %config_4_cpu --lower-replicate | FileCheck %s

// The tasks (one per node) keep the replicateID as their repId.
// CHECK-COUNT-4: repId = 7 : i64
// CHECK-NOT: "dhir.replicate"

//--- bad.mlir
module {
  "dhir.schedule"() <{inputs = [{name = "arg0", type = memref<8xf32>}, {name = "arg1", type = memref<8xf32>}], scheduleName = "f"}> ({
  ^bb0(%arg0: memref<8xf32>, %arg1: memref<8xf32>):
    // expected-error @below {{needs a signless integer or index 'replicateID', not 1 : ui32}}
    // expected-error @below {{failed to legalize operation 'dhir.replicate'}}
    "dhir.replicate"(%arg0, %arg1) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      %c0 = arith.constant 0 : index
      %c8 = arith.constant 8 : index
      %c1 = arith.constant 1 : index
      scf.for %i = %c0 to %c8 step %c1 {
        %0 = memref.load %arg0[%i] : memref<8xf32>
        memref.store %0, %arg1[%i] : memref<8xf32>
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 1 : ui32} : (memref<8xf32>, memref<8xf32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

// -----

module {
  "dhir.schedule"() <{inputs = [{name = "arg0", type = memref<8xf32>}, {name = "arg1", type = memref<8xf32>}], scheduleName = "f"}> ({
  ^bb0(%arg0: memref<8xf32>, %arg1: memref<8xf32>):
    // expected-error @below {{needs a signless integer or index 'replicateID', not "one"}}
    // expected-error @below {{failed to legalize operation 'dhir.replicate'}}
    "dhir.replicate"(%arg0, %arg1) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      %c0 = arith.constant 0 : index
      %c8 = arith.constant 8 : index
      %c1 = arith.constant 1 : index
      scf.for %i = %c0 to %c8 step %c1 {
        %0 = memref.load %arg0[%i] : memref<8xf32>
        memref.store %0, %arg1[%i] : memref<8xf32>
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = "one"} : (memref<8xf32>, memref<8xf32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

//--- good.mlir
module {
  "dhir.schedule"() <{inputs = [{name = "arg0", type = memref<8xf32>}, {name = "arg1", type = memref<8xf32>}], scheduleName = "f"}> ({
  ^bb0(%arg0: memref<8xf32>, %arg1: memref<8xf32>):
    "dhir.replicate"(%arg0, %arg1) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      %c0 = arith.constant 0 : index
      %c8 = arith.constant 8 : index
      %c1 = arith.constant 1 : index
      scf.for %i = %c0 to %c8 step %c1 {
        %0 = memref.load %arg0[%i] : memref<8xf32>
        memref.store %0, %arg1[%i] : memref<8xf32>
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 7 : i64} : (memref<8xf32>, memref<8xf32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()
}
