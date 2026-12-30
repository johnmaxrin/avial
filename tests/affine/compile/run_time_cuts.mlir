// REQUIRES: tier0
// RUN: %dhir_opt %s %config_4_cpu --lower-replicate | %dhir_opt -canonicalize -cse | FileCheck %s
// Fold the bounds only after runtime partitioning so we can inspect the
// resulting cuts without executing a huge loop. There are 2^63-1 iterations.
// Neither the signed distance nor three times the count fits in i64. The
// final row sent is the last executed IV, not the next multiple of the step.
// CHECK-LABEL: scheduleName = "large_step_two"
// CHECK-DAG: %[[LO:.*]] = arith.constant -9223372036854775808 : index
// CHECK-DAG: %[[A:.*]] = arith.constant -4611686018427387904 : index
// CHECK-DAG: %[[B:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[C:.*]] = arith.constant 4611686018427387902 : index
// CHECK-DAG: %[[END:.*]] = arith.constant 9223372036854775805 : index
// CHECK-DAG: %[[STEP:.*]] = arith.constant 2 : index
// CHECK: scf.parallel ({{.*}}) = (%[[LO]]) to (%[[A]]) step (%[[STEP]])
// CHECK: scf.parallel ({{.*}}) = (%[[A]]) to (%[[B]]) step (%[[STEP]])
// CHECK: scf.parallel ({{.*}}) = (%[[B]]) to (%[[C]]) step (%[[STEP]])
// CHECK: scf.parallel ({{.*}}) = (%[[C]]) to (%[[END]]) step (%[[STEP]])
// CHECK-NOT: scf.parallel
module {
  "dhir.schedule"() <{inputs = [{type = memref<1xi32>}], scheduleName = "large_step_two"}> ({
  ^bb0(%out: memref<1xi32>):
    %zero = arith.constant 0 : index
    %step = arith.constant 2 : index
    %min = arith.constant -9223372036854775808 : index
    %high = arith.constant 9223372036854775806 : index
    %lb = arith.addi %min, %zero : index
    %ub = arith.addi %high, %zero : index
    %one = arith.constant 1 : i32
    "dhir.replicate"(%out) <{operandSegmentSizes = array<i32: 0, 1>}> ({
      scf.for %i = %lb to %ub step %step {
        %in = arith.cmpi eq, %i, %zero : index
        scf.if %in {
          memref.store %one, %out[%i] : memref<1xi32>
        }
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 1 : i64} : (memref<1xi32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()

  // Reversing a signed interval can make the machine subtraction positive.
  // After folding, every shard must be empty.
  // CHECK-LABEL: scheduleName = "empty_reversed"
  // CHECK-NOT: scf.parallel
  // CHECK-NOT: memref.store
  "dhir.schedule"() <{inputs = [{type = memref<1xi32>}], scheduleName = "empty_reversed"}> ({
  ^bb0(%out: memref<1xi32>):
    %zero = arith.constant 0 : index
    %step = arith.constant 1 : index
    %min = arith.constant -9223372036854775808 : index
    %ub = arith.addi %min, %zero : index
    %one = arith.constant 1 : i32
    "dhir.replicate"(%out) <{operandSegmentSizes = array<i32: 0, 1>}> ({
      scf.for %i = %step to %ub step %step {
        memref.store %one, %out[%i] : memref<1xi32>
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 1 : i64} : (memref<1xi32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()
}
