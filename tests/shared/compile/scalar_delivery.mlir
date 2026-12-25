// REQUIRES: tier0
// RUN: %dhir_opt %s --convert-std-to-dhir -o %t.saved
// RUN: %dhir_opt %t.saved --convert-dhir-to-mpi | FileCheck %s
// RUN: sed 's/"dhir.task"(%first,/"dhir.task"(%address,/' %s > %t.bad
// RUN: not %dhir_opt %t.bad --convert-std-to-dhir --convert-dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=BAD
// BAD: cannot establish scalar sources for distributed payload
// Both the explicit block operand and the implicit capture use the packed
// values. A serial observer still gets its local input.
// CHECK-LABEL: func.func @arguments
// CHECK: %[[PACK:.*]] = memref.alloca() : memref<2xf32>
// CHECK: memref.store %arg0, %[[PACK]]
// CHECK: memref.store %arg1, %[[PACK]]
// CHECK: call @dhir_comm_bcast
// CHECK: %[[A:.*]] = memref.load %[[PACK]]
// CHECK: %[[B:.*]] = memref.load %[[PACK]]
// CHECK: memref.store %arg0, %arg2
// CHECK-NOT: call @dhir_comm_bcast
// CHECK: arith.addf %[[A]], %[[B]]
// CHECK-LABEL: func.func @snapshot
// CHECK: scf.if
// CHECK: %[[ORIG:.*]] = memref.load %arg0[
// CHECK: memref.store %[[ORIG]], %[[SLOT:.*]][
// CHECK: call @dhir_comm_bcast
// CHECK: %[[SAVED:.*]] = memref.load %[[SLOT]][
// CHECK: memref.store %{{.*}}, %arg0[
// CHECK-NOT: memref.load %arg0
// CHECK: memref.store %[[SAVED]], %arg0[
#n0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
#n1 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node1", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#n0, #n1]} {
  func.func @arguments(%x: f32, %y: f32, %out: memref<1xf32>) {
    %c0 = arith.constant 0 : index
    memref.store %x, %out[%c0] : memref<1xf32>
    %t = "dhir.task"(%x, %out) <{target = #n1, operandSegmentSizes = array<i32: 1, 1, 0, 0>, partitioned = false, outRanges = array<i64: 0, 1>}> ({
    ^bb0(%a: f32, %b: memref<1xf32>):
      %sum = arith.addf %a, %y : f32
      memref.store %sum, %b[%c0] : memref<1xf32>
      "dhir.yield"() : () -> ()
    }) : (f32, memref<1xf32>) -> !dhir.taskref
    return
  }
  func.func @snapshot(%out: memref<1xi64>) {
    %c0 = arith.constant 0 : index
    %p = memref.extract_aligned_pointer_as_index %out : memref<1xi64> -> index
    %address = arith.index_cast %p : index to i64
    %first = memref.load %out[%c0] : memref<1xi64>
    memref.store %address, %out[%c0] : memref<1xi64>
    %t = "dhir.task"(%first, %out) <{target = #n1, operandSegmentSizes = array<i32: 1, 1, 0, 0>, partitioned = false, outRanges = array<i64: 0, 1>}> ({
    ^bb0(%a: i64, %b: memref<1xi64>):
      memref.store %a, %b[%c0] : memref<1xi64>
      "dhir.yield"() : () -> ()
    }) : (i64, memref<1xi64>) -> !dhir.taskref
    return
  }
}
