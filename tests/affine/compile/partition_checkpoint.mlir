// REQUIRES: tier0
// The original CPU axis tag and the current recipe lower identically.
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --lower-replicate -o %t.axis
// RUN: sed 's/dhir.partition_axes/dhir.cpu_shard/g' %s > %t.old.mlir
// RUN: %dhir_opt %t.old.mlir %configs/system_config_2_cpu.json --lower-replicate -o %t.legacy
// RUN: diff -u %t.legacy %t.axis
// RUN: FileCheck %s --check-prefix=AXIS --input-file=%t.axis
// RUN: sed 's/dhir.partition_axes/dhir.partition_axes, dhir.node_zero/g' %s > %t.conflict
// RUN: not %dhir_opt %t.conflict 2>&1 | FileCheck %s --check-prefix=CONFLICT
// RUN: sed 's/dhir.partition_axes/dhir.partition_axes = false/g' %s > %t.bad
// RUN: not %dhir_opt %t.bad 2>&1 | FileCheck %s --check-prefix=TYPE
// RUN: sed 's/dhir.partition_axes/dhir.node_zero/g' %s > %t.root.mlir
// RUN: %dhir_opt %t.root.mlir %configs/system_config_2_cpu.json --lower-replicate | FileCheck %s --check-prefix=ROOT
// CONFLICT: conflicting partition recipes
// TYPE: dhir.partition_axes must be a unit attribute on dhir.replicate
// AXIS-COUNT-2: "dhir.task"{{.*}}localOutputs = array<i64: 0>{{.*}}outputPartitionDims = array<i64: 0>
// ROOT: "dhir.task"{{.*}}localOutputs = array<i64: 0>{{.*}}outRanges = array<i64: 0, 5>
// ROOT-NOT: "dhir.task"
module {
  "dhir.schedule"() <{inputs = [{type = memref<5xi32>}], scheduleName = "recipe"}> ({
  ^bb0(%out: memref<5xi32>):
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c5 = arith.constant 5 : index
    %v = arith.constant 3 : i32
    "dhir.replicate"(%out) <{operandSegmentSizes = array<i32: 0, 1>}> ({
      scf.for %i = %c0 to %c5 step %c1 {
        memref.store %v, %out[%i] : memref<5xi32>
      }
      "dhir.yield"() : () -> ()
    }) {dhir.partition_axes, dhir.infer_delivery, replicateID = 7 : i64} : (memref<5xi32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()
}
