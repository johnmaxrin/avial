// REQUIRES: tier0
// A transfer moves every cell in the slab. Even with no explicit input,
// a conditional writer on a new node must receive the preceding version
// before its own slab is sent back to the root.
// RUN: %dhir_opt %s --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s
// CHECK-LABEL: func.func @partial_update
// CHECK: memref.store
// CHECK: call @dhir_comm_bcast(
// CHECK: memref.store
// CHECK: mpi.send(

#n0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
#n1 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node1", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#n0, #n1]} {
  func.func @partial_update(%a: memref<4xi32>, %update: i1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %first = arith.constant 23 : i32
    %second = arith.constant 59 : i32
    %t0 = "dhir.task"(%a, %a) <{target = #n0, shardGroup = 1 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 0, 4>}> ({
      scf.for %i = %c0 to %c4 step %c1 {
        memref.store %first, %a[%i] : memref<4xi32>
      }
      "dhir.yield"() : () -> ()
    }) {repId = 1 : i64} : (memref<4xi32>, memref<4xi32>) -> !dhir.taskref
    %t1 = "dhir.task"(%a, %a) <{target = #n1, shardGroup = 2 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 0, 4>}> ({
      scf.for %i = %c0 to %c4 step %c1 {
        scf.if %update {
          memref.store %second, %a[%i] : memref<4xi32>
        }
      }
      "dhir.yield"() : () -> ()
    }) {repId = 2 : i64} : (memref<4xi32>, memref<4xi32>) -> !dhir.taskref
    return
  }
}
