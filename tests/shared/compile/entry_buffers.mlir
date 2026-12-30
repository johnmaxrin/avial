// REQUIRES: tier0
// RUN: %dhir_opt %s --convert-std-to-dhir -o %t.saved
// RUN: %dhir_opt %t.saved --convert-dhir-to-mpi | FileCheck %s
// RUN: sed 's/{dhir.replicated}/{dhir.replicated = false}/' %s > %t.bad
// RUN: not %dhir_opt %t.bad --convert-std-to-dhir 2>&1 | FileCheck %s --check-prefix=BAD
// BAD: requires dhir.replicated to be a unit attribute on a ranked memref

#n0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
#n1 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node1", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#n0, #n1]} {
  // A replicated argument supplies this load directly. The other input
  // is private to the task. The subsequent serial load uses local storage.
  // CHECK-LABEL: func.func @mixed
  // CHECK-NOT: call @dhir_comm_bcast
  // CHECK: memref.copy %arg1, %[[COPY:.*]] :
  // CHECK: call @dhir_comm_bcast
  // CHECK-NOT: call @dhir_comm_bcast
  // CHECK: memref.load %arg0[
  // CHECK: memref.load %[[COPY]][
  // CHECK: memref.dealloc %[[COPY]]
  // CHECK: memref.load %arg1[
  func.func @mixed(%a: memref<1xi32> {dhir.replicated}, %b: memref<1xi32>) {
    %z = arith.constant 0 : index
    %out = memref.alloc() : memref<1xi32>
    %t = "dhir.task"(%a, %b, %out) <{target = #n1, operandSegmentSizes = array<i32: 2, 1, 0, 0>, partitioned = false, outRanges = array<i64: 0, 1>}> ({
      %x = memref.load %a[%z] : memref<1xi32>
      %y = memref.load %b[%z] : memref<1xi32>
      %s = arith.addi %x, %y : i32
      memref.store %s, %out[%z] : memref<1xi32>
      "dhir.yield"() : () -> ()
    }) : (memref<1xi32>, memref<1xi32>, memref<1xi32>) -> !dhir.taskref
    %local = memref.load %b[%z] : memref<1xi32>
    memref.dealloc %out : memref<1xi32>
    return
  }

  // CHECK-LABEL: func.func @alias_write
  // CHECK: memref.store {{.*}}, %arg1
  // CHECK: memref.copy %arg0, %[[INPUT:.*]] :
  // CHECK: call @dhir_comm_bcast
  // CHECK: memref.load %[[INPUT]][
  func.func @alias_write(%a: memref<1xi32> {dhir.replicated}, %alias: memref<1xi32>) {
    %z = arith.constant 0 : index
    %one = arith.constant 1 : i32
    memref.store %one, %alias[%z] : memref<1xi32>
    %out = memref.alloc() : memref<1xi32>
    %t = "dhir.task"(%a, %out) <{target = #n1, operandSegmentSizes = array<i32: 1, 1, 0, 0>, partitioned = false, outRanges = array<i64: 0, 1>}> ({
      %x = memref.load %a[%z] : memref<1xi32>
      memref.store %x, %out[%z] : memref<1xi32>
      "dhir.yield"() : () -> ()
    }) : (memref<1xi32>, memref<1xi32>) -> !dhir.taskref
    memref.dealloc %out : memref<1xi32>
    return
  }
}
