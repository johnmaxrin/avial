// REQUIRES: tier0
// DHIR-CATEGORY: negative-check
// A dhir.task without a needBroadcast attribute (hand-written, or from a pass
// that does not set it) is not broadcast; it used to crash convert-dhir-to-mpi.
// RUN: %dhir_opt %s --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
#node1 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node1", "gpu_count" = 0 : i32>

// CHECK-LABEL: func.func @no_attr(
// CHECK:         mpi.barrier
// Node 1's rows are gathered on rank 0, and not broadcast.
// CHECK:         mpi.recv
// CHECK:         mpi.send
// CHECK-NOT:     scf.for
// CHECK:         mpi.barrier
// CHECK-NEXT:    return
module attributes {dhir.target_devices = [#node0, #node1]} {
  func.func @no_attr(%o: memref<4xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %one = arith.constant 1.0 : f32
    %s0 = memref.subview %o[0] [2] [1] : memref<4xf32> to memref<2xf32, strided<[1]>>
    %t0 = "dhir.task"(%s0, %o) <{inpRanges = array<i64>, operandSegmentSizes = array<i32: 0, 1, 1>, outRanges = array<i64: 0, 2>, target = #node0}> ({
    ^bb0(%a: memref<2xf32, strided<[1]>>):
      scf.for %i = %c0 to %c2 step %c1 {
        memref.store %one, %s0[%i] : memref<2xf32, strided<[1]>>
      }
      "dhir.yield"() : () -> ()
    }) {name = "0", partitioned = true, repId = 1 : i64} : (memref<2xf32, strided<[1]>>, memref<4xf32>) -> !dhir.taskref
    %s1 = memref.subview %o[2] [2] [1] : memref<4xf32> to memref<2xf32, strided<[1], offset: 2>>
    %t1 = "dhir.task"(%s1, %o) <{inpRanges = array<i64>, operandSegmentSizes = array<i32: 0, 1, 1>, outRanges = array<i64: 2, 4>, target = #node1}> ({
    ^bb0(%a: memref<2xf32, strided<[1], offset: 2>>):
      scf.for %i = %c0 to %c2 step %c1 {
        memref.store %one, %s1[%i] : memref<2xf32, strided<[1], offset: 2>>
      }
      "dhir.yield"() : () -> ()
    }) {name = "1", partitioned = true, repId = 1 : i64} : (memref<2xf32, strided<[1], offset: 2>>, memref<4xf32>) -> !dhir.taskref
    return
  }
}
