// REQUIRES: tier0
// DHIR-CATEGORY: memory
// RUN: %dhir_opt %s --convert-std-to-dhir --emit-bytecode | %dhir_opt --convert-dhir-to-mpi | FileCheck %s
// RUN: sed '/%consume =/s/target = #n0/target = #n1/' %s > %t.peer
// RUN: %dhir_opt %t.peer --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s --check-prefix=ALL
// RUN: sed 's|^    // observe |    |' %s > %t.observed
// RUN: %dhir_opt %t.observed --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s --check-prefix=ALL

// The first copy feeds private padding on node zero. The second writes
// caller storage on every rank, so the result still needs a broadcast.
// CHECK-LABEL: func.func @pad(
// CHECK: %[[NODE:.*]] = memref.load
// CHECK: memref.store
// CHECK-NOT: call @dhir_comm_
// CHECK: %[[ROOT:.*]] = arith.cmpi eq, %[[NODE]],
// CHECK-NEXT: scf.if %[[ROOT]] {
// CHECK-NEXT: memref.copy {{.*}} to memref<1xi32, strided
// CHECK-NEXT: }
// CHECK-NOT: call @dhir_comm_
// CHECK: memref.load {{.*}} : memref<3xi32>
// CHECK: call @dhir_comm_bcast(
// CHECK-NOT: scf.if
// CHECK: memref.copy {{.*}}, %arg0
// CHECK: mpi.barrier

// Either a peer task or an explicit observation of the padded buffer
// keeps the first copy on every rank and its source must arrive first.
// ALL-LABEL: func.func @pad(
// ALL: call @dhir_comm_bcast(
// ALL-NOT: scf.if
// ALL: memref.copy {{.*}} to memref<1xi32, strided
// ALL: memref.load {{.*}} : memref<3xi32>
// ALL: memref.copy {{.*}}, %arg0

#n0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
#n1 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node1", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#n0, #n1]} {
  func.func @pad(%out: memref<1xi32>) {
    %zero = arith.constant 0 : i32
    %x = arith.constant 7 : i32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %src = memref.alloc() : memref<1xi32>
    %produce = "dhir.task"(%src) <{target = #n0, operandSegmentSizes = array<i32: 0, 1, 0, 0>, localOutputs = array<i64: 0>, partitioned = false, outRanges = array<i64: 0, 1>}> ({
      memref.store %x, %src[%c0] : memref<1xi32>
      "dhir.yield"() : () -> ()
    }) : (memref<1xi32>) -> !dhir.taskref
    %pad = memref.alloc() : memref<3xi32>
    memref.store %zero, %pad[%c0] : memref<3xi32>
    memref.store %zero, %pad[%c2] : memref<3xi32>
    %middle = memref.subview %pad[1] [1] [1] : memref<3xi32> to memref<1xi32, strided<[1], offset: 1>>
    memref.copy %src, %middle : memref<1xi32> to memref<1xi32, strided<[1], offset: 1>>
    // observe "dhir.observe"(%pad) : (memref<3xi32>) -> ()
    %result = memref.alloc() : memref<1xi32>
    %consume = "dhir.task"(%pad, %result) <{target = #n0, operandSegmentSizes = array<i32: 1, 1, 0, 0>, localOutputs = array<i64: 0>, partitioned = false, outRanges = array<i64: 0, 1>}> ({
      %v = memref.load %pad[%c1] : memref<3xi32>
      memref.store %v, %result[%c0] : memref<1xi32>
      "dhir.yield"() : () -> ()
    }) : (memref<3xi32>, memref<1xi32>) -> !dhir.taskref
    memref.copy %result, %out : memref<1xi32> to memref<1xi32>
    memref.dealloc %result : memref<1xi32>
    memref.dealloc %pad : memref<3xi32>
    memref.dealloc %src : memref<1xi32>
    return
  }
}
