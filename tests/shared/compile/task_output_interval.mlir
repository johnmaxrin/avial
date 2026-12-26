// REQUIRES: tier0
// RUN: %dhir_opt %s --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s

#n0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
#n1 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node1", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#n0, #n1]} {
  // A one-element store does not establish that the transfer fits the buffer.
  // CHECK-LABEL: func.func @checked_interval
  // CHECK: memref.copy %arg0, %[[OLD:.*]] :
  // CHECK: call @dhir_comm_bcast(
  // CHECK: memref.dealloc %[[OLD]]
  // CHECK: %[[END:.*]] = arith.constant 100 : index
  // CHECK: %[[DIM:.*]] = memref.dim %arg0,
  // CHECK: %[[FIT:.*]] = arith.cmpi ule, %[[END]], %[[DIM]]
  // CHECK: cf.assert %[[FIT]], "invalid task transfer endpoints"
  // CHECK: memref.subview %arg0[0] [100] [1]
  // CHECK: mpi.send
  func.func @checked_interval(%out: memref<?xi32>) {
    %c0 = arith.constant 0 : index
    %one = arith.constant 1 : i32
    %t = "dhir.task"(%out) <{target = #n1, operandSegmentSizes = array<i32: 0, 1, 0, 0>, outRanges = array<i64: 0, 100>}> ({
      memref.store %one, %out[%c0] : memref<?xi32>
      "dhir.yield"() : () -> ()
    }) : (memref<?xi32>) -> !dhir.taskref
    return
  }

  // Empty owners must not form an out-of-bounds pointer for a zero count.
  // CHECK-LABEL: func.func @empty_interval
  // CHECK-NOT: invalid task transfer endpoints
  // CHECK: memref.subview %arg0[0] [0] [1]
  // CHECK: mpi.send
  func.func @empty_interval(%out: memref<1xi32>) {
    %t = "dhir.task"(%out) <{target = #n1, operandSegmentSizes = array<i32: 0, 1, 0, 0>, outRanges = array<i64: 100, 100>}> ({
      "dhir.yield"() : () -> ()
    }) : (memref<1xi32>) -> !dhir.taskref
    return
  }

  // A sliced output already denotes the exact region in global coordinates.
  // CHECK-LABEL: func.func @presliced
  // CHECK: %[[PART:.*]] = memref.subview %arg0[2] [2] [1]
  // CHECK: memref.copy %arg0, %[[IMAGE:.*]] :
  // CHECK: %[[SLICE:.*]] = memref.subview %[[IMAGE]][2] [2] [1]
  // CHECK: memref.copy %[[SLICE]], %[[PART]]
  // CHECK-NOT: memref.subview
  // CHECK-NOT: invalid task transfer endpoints
  // CHECK: mpi.send
  func.func @presliced(%out: memref<4xi32>) {
    %part = memref.subview %out[2] [2] [1] : memref<4xi32> to memref<2xi32, strided<[1], offset: 2>>
    %t = "dhir.task"(%part) <{target = #n1, operandSegmentSizes = array<i32: 0, 1, 0, 0>, outRanges = array<i64: 2, 4>}> ({
      "dhir.yield"() : () -> ()
    }) : (memref<2xi32, strided<[1], offset: 2>>) -> !dhir.taskref
    return
  }
}
