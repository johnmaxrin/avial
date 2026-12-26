// REQUIRES: tier0
// RUN: %dhir_opt %s --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s
// Logical node zero owns the second interval. Install the original value
// and its update once, then fold the earlier interval, including on reload.
// CHECK-LABEL: func.func @reversed
// CHECK: memref.copy %arg0, %[[ROOTPARTIAL:.*]] :
// CHECK-NOT: mpi.barrier
// CHECK-NOT: mpi.recv
// CHECK: memref.copy %[[ROOTPARTIAL]], %arg0
// CHECK: mpi.recv
// CHECK: arith.addi
// CHECK: memref.store {{.*}}, %arg0
// CHECK-NOT: memref.copy
// CHECK-NOT: mpi.recv
// CHECK: return
// RUN: sed 's/constant 0 : i32/constant 1 : i32/' %s > %t.identity.mlir
// RUN: not %dhir_opt %t.identity.mlir --convert-std-to-dhir --convert-dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=IDENTITY
// IDENTITY: requires a complete reduction identity fill
// RUN: sed 's/arith.addi/arith.muli/g' %s > %t.kind.mlir
// RUN: not %dhir_opt %t.kind.mlir --convert-std-to-dhir --convert-dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=KIND
// KIND: cannot prove the declared reduction update
// RUN: sed '/^      memref.copy /d' %s > %t.seed.mlir
// RUN: not %dhir_opt %t.seed.mlir --convert-std-to-dhir --convert-dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=SEED
// SEED: reduction partial read before initialization
// RUN: sed '/^    .*t1 = "dhir.task"/,/^    }) {repId/d' %s > %t.missing.mlir
// RUN: not %dhir_opt %t.missing.mlir --convert-std-to-dhir --convert-dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=MISSING
// MISSING: missing reduction owner

#n0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
#n1 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node1", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#n0, #n1]} {
  func.func @reversed(%a: memref<1xi32>) {
    %c0 = arith.constant 0 : index
    %two = arith.constant 2 : i32
    %three = arith.constant 3 : i32
    %zero = arith.constant 0 : i32
    %remote = memref.alloc() : memref<1xi32>
    %root = memref.alloc() : memref<1xi32>
    %t1 = "dhir.task"(%remote, %a) <{target = #n1, shardGroup = 1 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: -1>, outRanges = array<i64: 0, 1>, partialReduce = array<i64: 0>, partialReduceKinds = ["addi"]}> ({
      memref.store %zero, %remote[%c0] : memref<1xi32>
      %init = memref.load %remote[%c0] : memref<1xi32>
      %v = arith.addi %init, %three : i32
      memref.store %v, %remote[%c0] : memref<1xi32>
      "dhir.yield"() : () -> ()
    }) {repId = 1 : i64} : (memref<1xi32>, memref<1xi32>) -> !dhir.taskref
    %t0 = "dhir.task"(%root, %a) <{target = #n0, shardGroup = 1 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: -1>, outRanges = array<i64: 1, 2>, partialReduce = array<i64: 0>, partialReduceKinds = ["addi"]}> ({
      memref.copy %a, %root : memref<1xi32> to memref<1xi32>
      %init = memref.load %root[%c0] : memref<1xi32>
      %v = arith.addi %init, %two : i32
      memref.store %v, %root[%c0] : memref<1xi32>
      "dhir.yield"() : () -> ()
    }) {repId = 1 : i64} : (memref<1xi32>, memref<1xi32>) -> !dhir.taskref
    memref.dealloc %remote : memref<1xi32>
    memref.dealloc %root : memref<1xi32>
    return
  }
}
