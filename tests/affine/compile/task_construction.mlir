// REQUIRES: tier0
// The direct and axis builders preserve explicit floors and four segments.
// A narrow replication ID is valid. The group descriptor is always i64.
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --lower-replicate | %dhir_opt | FileCheck %s
// RUN: sed 's/replicateID = 7 : i32/replicateID = -1 : i32/' %s > %t.negative.mlir
// RUN: not %dhir_opt %t.negative.mlir %configs/system_config_2_cpu.json --lower-replicate 2>&1 | FileCheck %s --check-prefix=NEG
// RUN: sed 's/replicateID = 7 : i32/replicateID = 7 : ui32/' %s > %t.unsigned.mlir
// RUN: not %dhir_opt %t.unsigned.mlir %configs/system_config_2_cpu.json --lower-replicate 2>&1 | FileCheck %s --check-prefix=TYPE
// NEG: shardGroup requires a nonnegative replicateID
// TYPE: needs a signless integer or index 'replicateID', not 7 : ui32
// CHECK-COUNT-2: needBroadcast = true, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outRanges = {{.*}}, outputPartitionDims = array<i64: 0>, shardGroup = 7 : i64
// CHECK: repId = 7 : i32
// CHECK-COUNT-2: needBroadcast = true, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outRanges = {{.*}}, target =
// CHECK: repId = 9223372036854775807 : i64
// CHECK-COUNT-2: repId = 8 : i64
module {
  "dhir.schedule"() <{inputs = [{type = memref<8xi32>}], scheduleName = "construct"}> ({
  ^bb0(%out: memref<8xi32>):
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %v = arith.constant 3 : i32
    "dhir.replicate"(%out) <{operandSegmentSizes = array<i32: 0, 1>}> ({
      scf.for %i = %c0 to %c8 step %c1 {
        memref.store %v, %out[%i] : memref<8xi32>
      }
      "dhir.yield"() : () -> ()
    }) {dhir.cpu_shard, forceBroadcast, replicateID = 7 : i32} : (memref<8xi32>) -> ()
    "dhir.replicate"(%out) <{operandSegmentSizes = array<i32: 0, 1>}> ({
      scf.for %i = %c0 to %c8 step %c1 {
        memref.store %v, %out[%i] : memref<8xi32>
      }
      "dhir.yield"() : () -> ()
    }) {forceBroadcast, replicateID = 9223372036854775807 : i64} : (memref<8xi32>) -> ()
    "dhir.replicate"(%out) <{operandSegmentSizes = array<i32: 0, 1>}> ({
      scf.for %i = %c0 to %c8 step %c1 {
        memref.store %v, %out[%i] : memref<8xi32>
      }
      "dhir.yield"() : () -> ()
    }) : (memref<8xi32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()
}
