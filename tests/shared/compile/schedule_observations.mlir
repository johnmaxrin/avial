// REQUIRES: tier0
// RUN: %dhir_opt %s --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s
// A checkpoint's localOutputs cannot suppress a serial reader. The second
// result has separate storage and no readers. Only one transfer is needed.
// CHECK-LABEL: func.func @serial_observer
// CHECK: memref.store
// CHECK: memref.store
// CHECK-NOT: mpi.send
// CHECK: call @dhir_comm_bcast(
// CHECK-NOT: call @dhir_comm_bcast(
// CHECK: memref.load
// CHECK: memref.dealloc

#n0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
#n1 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node1", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#n0, #n1]} {
  func.func @serial_observer() {
    %a = memref.alloc() : memref<1xi32>
    %b = memref.alloc() : memref<1xi32>
    %c0 = arith.constant 0 : index
    %one = arith.constant 1 : i32
    %t = "dhir.task"(%a, %b) <{target = #n0, localOutputs = array<i64: 0, 1>, operandSegmentSizes = array<i32: 0, 2, 0, 0>, partitioned = false, outRanges = array<i64: 0, 1>}> ({
      memref.store %one, %a[%c0] : memref<1xi32>
      memref.store %one, %b[%c0] : memref<1xi32>
      "dhir.yield"() : () -> ()
    }) : (memref<1xi32>, memref<1xi32>) -> !dhir.taskref
    %seen = memref.load %a[%c0] : memref<1xi32>
    memref.dealloc %a : memref<1xi32>
    memref.dealloc %b : memref<1xi32>
    return
  }

  // A later shard captures just the first result. Stage boundaries used to
  // override local placement for the whole producer, including the dead %b.
  // CHECK-LABEL: func.func @stage_observer
  // CHECK: memref.store
  // CHECK: memref.store
  // CHECK: call @dhir_comm_bcast(
  // CHECK-NOT: call @dhir_comm_bcast(
  // CHECK: scf.for
  // CHECK: memref.load
  // CHECK: memref.store
  func.func @stage_observer(%out: memref<1xi32>) {
    %a = memref.alloc() : memref<1xi32>
    %b = memref.alloc() : memref<1xi32>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %one = arith.constant 1 : i32
    %t = "dhir.task"(%a, %b) <{target = #n0, localOutputs = array<i64: 0, 1>, operandSegmentSizes = array<i32: 0, 2, 0, 0>, partitioned = false, outRanges = array<i64: 0, 1>}> ({
      memref.store %one, %a[%c0] : memref<1xi32>
      memref.store %one, %b[%c0] : memref<1xi32>
      "dhir.yield"() : () -> ()
    }) : (memref<1xi32>, memref<1xi32>) -> !dhir.taskref
    %u = "dhir.task"(%out, %out) <{target = #n1, shardGroup = 1 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 0, 1>}> ({
      scf.for %i = %c0 to %c1 step %c1 {
        %v = memref.load %a[%i] : memref<1xi32>
        memref.store %v, %out[%i] : memref<1xi32>
      }
      "dhir.yield"() : () -> ()
    }) {repId = 1 : i64} : (memref<1xi32>, memref<1xi32>) -> !dhir.taskref
    memref.dealloc %a : memref<1xi32>
    memref.dealloc %b : memref<1xi32>
    return
  }

  // A repeated replication ID cannot move the consumer ahead of delivery.
  // CHECK-LABEL: func.func @reused_id
  // CHECK: memref.store
  // CHECK: call @dhir_comm_bcast(
  // CHECK: memref.load
  // CHECK: memref.store
  func.func @reused_id(%out: memref<1xi32>) {
    %a = memref.alloc() : memref<1xi32>
    %c0 = arith.constant 0 : index
    %one = arith.constant 1 : i32
    %t = "dhir.task"(%a) <{target = #n0, localOutputs = array<i64: 0>, operandSegmentSizes = array<i32: 0, 1, 0, 0>, partitioned = false, outRanges = array<i64: 0, 1>}> ({
      memref.store %one, %a[%c0] : memref<1xi32>
      "dhir.yield"() : () -> ()
    }) {repId = 7 : i64} : (memref<1xi32>) -> !dhir.taskref
    %u = "dhir.task"(%out) <{target = #n1, operandSegmentSizes = array<i32: 0, 1, 0, 0>, partitioned = false, outRanges = array<i64: 0, 1>}> ({
      %v = memref.load %a[%c0] : memref<1xi32>
      memref.store %v, %out[%c0] : memref<1xi32>
      "dhir.yield"() : () -> ()
    }) {repId = 7 : i64} : (memref<1xi32>) -> !dhir.taskref
    memref.dealloc %a : memref<1xi32>
    return
  }
}
