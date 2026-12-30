// REQUIRES: tier0
// First publish as part of the two-owner group.
// RUN: sed '/^    .*publish = "dhir.task"/,/^    }) {repId/d' %s > %t.early.mlir
// RUN: %dhir_opt %t.early.mlir --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s
// Drop the first broadcast request. The later publication still needs both
// cells assembled, including the unchanged slice on the second owner.
// RUN: sed '/^    .*t0 = /s/broadcastOutputs = array<i64: 0>, //' %s > %t.mlir
// RUN: %dhir_opt %t.mlir --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s --check-prefix=LATER
// LATER-LABEL: func.func @cooperate
// LATER: memref.store {{.*}} : memref<1xi32, strided<[1], offset: 1>>
// LATER: mpi.send(
// LATER: memref.store
// LATER: call @dhir_comm_bcast(
// LATER: memref.load {{.*}} : memref<1xi32, strided<[1], offset: 1>>

#n0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
#n1 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node1", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#n0, #n1]} {
  // Only the second owner needs the previous task's result. The first
  // must wait too. Its broadcast cannot publish A before both stores.
  // CHECK-LABEL: func.func @cooperate
  // CHECK: memref.store
  // CHECK-NOT: mpi.barrier
  // CHECK: memref.store
  // CHECK-NOT: mpi.barrier
  // CHECK: memref.load
  // CHECK: memref.store
  // CHECK: mpi.send(
  // CHECK: call @dhir_comm_bcast(
  // CHECK: memref.load {{.*}} : memref<1xi32, strided<[1], offset: 1>>
  func.func @cooperate(%out: memref<1xi32>) {
    %a = memref.alloc() : memref<2xi32>
    %tmp = memref.alloc() : memref<1xi32>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %seven = arith.constant 7 : i32
    %left = memref.subview %a[0] [1] [1] : memref<2xi32> to memref<1xi32, strided<[1]>>
    %right = memref.subview %a[1] [1] [1] : memref<2xi32> to memref<1xi32, strided<[1], offset: 1>>
    %prev = "dhir.task"(%tmp, %tmp) <{target = #n1, shardGroup = 1 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 0, 1>}> ({
      scf.for %i = %c0 to %c1 step %c1 {
        memref.store %seven, %tmp[%i] : memref<1xi32>
      }
      "dhir.yield"() : () -> ()
    }) {repId = 1 : i64} : (memref<1xi32>, memref<1xi32>) -> !dhir.taskref
    %t0 = "dhir.task"(%left, %a) <{broadcastOutputs = array<i64: 0>, target = #n0, shardGroup = 2 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 0, 1>}> ({
      memref.store %seven, %left[%c0] : memref<1xi32, strided<[1]>>
      "dhir.yield"() : () -> ()
    }) {repId = 2 : i64} : (memref<1xi32, strided<[1]>>, memref<2xi32>) -> !dhir.taskref
    %t1 = "dhir.task"(%tmp, %right, %a) <{target = #n1, shardGroup = 2 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 1, 2>}> ({
      %v = memref.load %tmp[%c0] : memref<1xi32>
      memref.store %v, %right[%c0] : memref<1xi32, strided<[1], offset: 1>>
      "dhir.yield"() : () -> ()
    }) {repId = 2 : i64} : (memref<1xi32>, memref<1xi32, strided<[1], offset: 1>>, memref<2xi32>) -> !dhir.taskref
    // A new partial update on node zero publishes both cells. Omitting
    // the previous gather would also discard node one's still-live cell.
    %publish = "dhir.task"(%left, %a) <{broadcastOutputs = array<i64: 0>, target = #n0, shardGroup = 4 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 0, 1>}> ({
      memref.store %seven, %left[%c0] : memref<1xi32, strided<[1]>>
      "dhir.yield"() : () -> ()
    }) {repId = 4 : i64} : (memref<1xi32, strided<[1]>>, memref<2xi32>) -> !dhir.taskref
    %use = "dhir.task"(%right, %out, %out) <{target = #n1, shardGroup = 3 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 0, 1>}> ({
      scf.for %i = %c0 to %c1 step %c1 {
        %v = memref.load %right[%i] : memref<1xi32, strided<[1], offset: 1>>
        memref.store %v, %out[%i] : memref<1xi32>
      }
      "dhir.yield"() : () -> ()
    }) {repId = 3 : i64} : (memref<1xi32, strided<[1], offset: 1>>, memref<1xi32>, memref<1xi32>) -> !dhir.taskref
    memref.dealloc %a : memref<2xi32>
    memref.dealloc %tmp : memref<1xi32>
    return
  }
}
