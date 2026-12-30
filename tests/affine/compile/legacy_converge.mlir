// REQUIRES: tier0
// A legacy explicit converge preserves its existing highest-ID contract,
// even when a different task appears last in source order.
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --lower-replicate --lower-converge | FileCheck %s --implicit-check-not='"dhir.observe"'
// RUN: sed 's/{ConvergeID/{dhir.observe_exit, ConvergeID/' %s > %t.generated
// RUN: %dhir_opt %t.generated %configs/system_config_2_cpu.json --lower-replicate --lower-converge | FileCheck %s --check-prefix=EXIT --implicit-check-not='needBroadcast = true'
// CHECK-COUNT-2: needBroadcast = true
// CHECK: repId = 91 : i64
// CHECK-COUNT-2: needBroadcast = false
// CHECK: repId = 7 : i64
// EXIT: repId = 91 : i64
// EXIT: repId = 7 : i64
// EXIT: "dhir.observe"(%arg0) : (memref<8xi32>) -> ()
module {
  "dhir.schedule"() <{inputs = [{type = memref<8xi32>}], scheduleName = "legacy"}> ({
  ^bb0(%out: memref<8xi32>):
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %a = arith.constant 3 : i32
    %b = arith.constant 8 : i32
    "dhir.converge"(%out) <{operandSegmentSizes = array<i32: 0, 1>}> ({
      "dhir.replicate"(%out) <{operandSegmentSizes = array<i32: 0, 1>}> ({
        scf.for %i = %c0 to %c8 step %c1 {
          memref.store %a, %out[%i] : memref<8xi32>
        }
        "dhir.yield"() : () -> ()
      }) {replicateID = 91 : i64} : (memref<8xi32>) -> ()
      "dhir.replicate"(%out) <{operandSegmentSizes = array<i32: 0, 1>}> ({
        scf.for %i = %c0 to %c8 step %c1 {
          memref.store %b, %out[%i] : memref<8xi32>
        }
        "dhir.yield"() : () -> ()
      }) {replicateID = 7 : i64} : (memref<8xi32>) -> ()
      "dhir.yield"() : () -> ()
    }) {ConvergeID = 2 : i64} : (memref<8xi32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()
}
