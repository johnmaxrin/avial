// REQUIRES: tier0
// DHIR-CATEGORY: mpi-lowering
// RUN: %dhir_opt %s --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s

// The checkpoint has a matching outer input, but a task-local subview
// also appears in its actual reads. If the copy proof cannot cover both,
// retain full delivery and the original serial copy before the consumer.
// CHECK-LABEL: func.func @nested_read(
// CHECK: call @dhir_comm_allgather(
// CHECK: memref.copy {{.*}} : memref<2xi32> to memref<2xi32>
// CHECK: memref.load
// CHECK: return
#n0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
#n1 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node1", "gpu_count" = 0 : i32>
#n2 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node2", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#n0, #n1, #n2]} {
  func.func @nested_read(%out: memref<1xi32>) {
    %a = memref.alloc() : memref<2xi32>
    %b = memref.alloc() : memref<2xi32>
    %c0 = arith.constant 0 : index
    %one = arith.constant 1 : i32
    %left = memref.subview %a[0] [1] [1] : memref<2xi32> to memref<1xi32, strided<[1]>>
    %right = memref.subview %a[1] [1] [1] : memref<2xi32> to memref<1xi32, strided<[1], offset: 1>>
    %t0 = "dhir.task"(%left, %a) <{target = #n0, shardGroup = 1 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 0, 1>}> ({
      memref.store %one, %left[%c0] : memref<1xi32, strided<[1]>>
      "dhir.yield"() : () -> ()
    }) {repId = 1 : i64} : (memref<1xi32, strided<[1]>>, memref<2xi32>) -> !dhir.taskref
    %t1 = "dhir.task"(%right, %a) <{target = #n1, shardGroup = 1 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 1, 2>}> ({
      memref.store %one, %right[%c0] : memref<1xi32, strided<[1], offset: 1>>
      "dhir.yield"() : () -> ()
    }) {repId = 1 : i64} : (memref<1xi32, strided<[1], offset: 1>>, memref<2xi32>) -> !dhir.taskref
    memref.copy %a, %b : memref<2xi32> to memref<2xi32>
    %rows = memref.subview %b[0] [1] [1] : memref<2xi32> to memref<1xi32, strided<[1]>>
    %use = "dhir.task"(%rows, %out) <{target = #n0, operandSegmentSizes = array<i32: 1, 1, 0, 0>, partitioned = false, outRanges = array<i64: 0, 1>}> ({
      %sub = memref.subview %rows[0] [1] [1] : memref<1xi32, strided<[1]>> to memref<1xi32, strided<[1]>>
      %v = memref.load %sub[%c0] : memref<1xi32, strided<[1]>>
      memref.store %v, %out[%c0] : memref<1xi32>
      "dhir.yield"() : () -> ()
    }) {repId = 2 : i64} : (memref<1xi32, strided<[1]>>, memref<1xi32>) -> !dhir.taskref
    memref.dealloc %b : memref<2xi32>
    memref.dealloc %a : memref<2xi32>
    return
  }

  // Both producers agree on the one downstream reader's slice, but
  // disagree on who owns the second row. The second component must
  // deliver both rows before reusing the first component's forwarding cut.
  // CHECK-LABEL: func.func @different_owners(
  // CHECK: call @dhir_comm_allgather(
  // CHECK-COUNT-2: memref.copy {{.*}} : memref<1x1xi32, strided
  // CHECK: memref.copy {{.*}} : memref<2x1xi32> to memref<2x1xi32, strided
  // CHECK-COUNT-2: memref.copy {{.*}} : memref<1x2xi32, strided
  // CHECK: memref.load
  // CHECK: return
  func.func @different_owners(%out: memref<1xi32>) {
    %a = memref.alloc() : memref<2x1xi32>
    %b = memref.alloc() : memref<2x1xi32>
    %t = memref.alloc() : memref<2x2xi32>
    %p = memref.alloc() : memref<2x2xi32>
    %c0 = arith.constant 0 : index
    %one = arith.constant 1 : i32
    %a0 = memref.subview %a[0, 0] [1, 1] [1, 1] : memref<2x1xi32> to memref<1x1xi32, strided<[1, 1]>>
    %taska0 = "dhir.task"(%a0, %a) <{target = #n0, shardGroup = 1 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 0, 1>}> ({
      memref.store %one, %a0[%c0, %c0] : memref<1x1xi32, strided<[1, 1]>>
      "dhir.yield"() : () -> ()
    }) {repId = 1 : i64} : (memref<1x1xi32, strided<[1, 1]>>, memref<2x1xi32>) -> !dhir.taskref
    %a1 = memref.subview %a[1, 0] [1, 1] [1, 1] : memref<2x1xi32> to memref<1x1xi32, strided<[1, 1], offset: 1>>
    %taska1 = "dhir.task"(%a1, %a) <{target = #n1, shardGroup = 1 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 1, 2>}> ({
      memref.store %one, %a1[%c0, %c0] : memref<1x1xi32, strided<[1, 1], offset: 1>>
      "dhir.yield"() : () -> ()
    }) {repId = 1 : i64} : (memref<1x1xi32, strided<[1, 1], offset: 1>>, memref<2x1xi32>) -> !dhir.taskref
    %b0 = memref.subview %b[0, 0] [1, 1] [1, 1] : memref<2x1xi32> to memref<1x1xi32, strided<[1, 1]>>
    %taskb0 = "dhir.task"(%b0, %b) <{target = #n0, shardGroup = 2 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 0, 1>}> ({
      memref.store %one, %b0[%c0, %c0] : memref<1x1xi32, strided<[1, 1]>>
      "dhir.yield"() : () -> ()
    }) {repId = 2 : i64} : (memref<1x1xi32, strided<[1, 1]>>, memref<2x1xi32>) -> !dhir.taskref
    %b1 = memref.subview %b[1, 0] [1, 1] [1, 1] : memref<2x1xi32> to memref<1x1xi32, strided<[1, 1], offset: 1>>
    %taskb1 = "dhir.task"(%b1, %b) <{target = #n2, shardGroup = 2 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 1, 2>}> ({
      memref.store %one, %b1[%c0, %c0] : memref<1x1xi32, strided<[1, 1], offset: 1>>
      "dhir.yield"() : () -> ()
    }) {repId = 2 : i64} : (memref<1x1xi32, strided<[1, 1], offset: 1>>, memref<2x1xi32>) -> !dhir.taskref

    %l = memref.subview %t[0, 0] [2, 1] [1, 1] : memref<2x2xi32> to memref<2x1xi32, strided<[2, 1]>>
    memref.copy %a, %l : memref<2x1xi32> to memref<2x1xi32, strided<[2, 1]>>
    %r = memref.subview %t[0, 1] [2, 1] [1, 1] : memref<2x2xi32> to memref<2x1xi32, strided<[2, 1], offset: 1>>
    memref.copy %b, %r : memref<2x1xi32> to memref<2x1xi32, strided<[2, 1], offset: 1>>
    memref.copy %t, %p : memref<2x2xi32> to memref<2x2xi32>
    %row = memref.subview %p[0, 0] [1, 2] [1, 1] : memref<2x2xi32> to memref<1x2xi32, strided<[2, 1]>>
    %use = "dhir.task"(%row, %out) <{target = #n0, operandSegmentSizes = array<i32: 1, 1, 0, 0>, partitioned = false, outRanges = array<i64: 0, 1>}> ({
      %v = memref.load %row[%c0, %c0] : memref<1x2xi32, strided<[2, 1]>>
      memref.store %v, %out[%c0] : memref<1xi32>
      "dhir.yield"() : () -> ()
    }) {repId = 3 : i64} : (memref<1x2xi32, strided<[2, 1]>>, memref<1xi32>) -> !dhir.taskref
    memref.dealloc %p : memref<2x2xi32>
    memref.dealloc %t : memref<2x2xi32>
    memref.dealloc %b : memref<2x1xi32>
    memref.dealloc %a : memref<2x1xi32>
    return
  }
}
