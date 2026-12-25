// REQUIRES: tier0
// The two owners have nonoverlapping stores. Reads through block arguments
// and captures must also be independent. A checkpoint can change either one
// without changing the group, ranges or labels.
// RUN: %dhir_opt %s --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s
// RUN: sed '/^        %other = /s/%dst\[%j\]/%dst[%c0]/' %s > %t.raw.mlir
// RUN: not %dhir_opt %t.raw.mlir --convert-std-to-dhir --convert-dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=CONFLICT
// RUN: sed '/^        %first = /s/%a\[%i\]/%a[%c1]/' %s > %t.war.mlir
// RUN: not %dhir_opt %t.war.mlir --convert-std-to-dhir --convert-dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=CONFLICT
// RUN: sed '/^        %first = /s/%a\[%i\]/%b[%i]/' %s > %t.alias.mlir
// RUN: not %dhir_opt %t.alias.mlir --convert-std-to-dhir --convert-dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=CONFLICT
// CONFLICT: cannot prove independence from peer writes to shard output 0
// CHECK-LABEL: func.func @independent
// CHECK: memref.load {{.*}} : memref<2xi32>
// CHECK: memref.store
// CHECK: memref.load {{.*}} : memref<2xi32>
// CHECK: memref.store
// CHECK: mpi.send(

#n0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
#n1 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node1", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#n0, #n1]} {
  func.func @independent(%a: memref<2xi32>, %b: memref<2xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %one = arith.constant 1 : i32
    scf.for %k = %c0 to %c2 step %c1 {
      memref.store %one, %a[%k] : memref<2xi32>
    }
    %task0 = "dhir.task"(%a, %a) <{target = #n0, shardGroup = 1 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 0, 1>}> ({
      scf.for %i = %c0 to %c1 step %c1 {
        %first = memref.load %a[%i] : memref<2xi32>
        %x = arith.addi %first, %one : i32
        memref.store %x, %a[%i] : memref<2xi32>
      }
      "dhir.yield"() : () -> ()
    }) {repId = 1 : i64} : (memref<2xi32>, memref<2xi32>) -> !dhir.taskref
    %task1 = "dhir.task"(%a, %a) <{target = #n1, shardGroup = 1 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 1, 2>}> ({
    ^bb0(%dst: memref<2xi32>):
      scf.for %j = %c1 to %c2 step %c1 {
        %other = memref.load %dst[%j] : memref<2xi32>
        %y = arith.addi %other, %one : i32
        memref.store %y, %dst[%j] : memref<2xi32>
      }
      "dhir.yield"() : () -> ()
    }) {repId = 1 : i64} : (memref<2xi32>, memref<2xi32>) -> !dhir.taskref
    return
  }
}
