// REQUIRES: tier0
// DHIR-CATEGORY: mpi-lowering
// Regions of one buffer that every node needs move in one all-gather only if
// their union is one contiguous block. Before, two broadcast half rows of adjacent rows
// ([0,0] [1,4] and [1,0] [1,4] of a 4x8 buffer) were merged into [0,0] [2,4],
// which is not contiguous, so the lowering failed ("MPI transfer of a
// non-contiguous memref region is not supported"), although each half row
// alone can be sent.
// RUN: split-file %s %t
// RUN: %dhir_opt %t/half_rows.mlir --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s --check-prefix=HALF --implicit-check-not="memref<2x4xf32"
// RUN: %dhir_opt %t/one_bcast.mlir --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s --check-prefix=ONE
// RUN: %dhir_opt %t/nonadjacent.mlir --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s --check-prefix=NONADJ
// RUN: %dhir_opt %t/full_rows.mlir --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s --check-prefix=FULL

// Each half row is broadcast on its own.
// HALF-NOT: dhir_comm_allgather
// HALF: memref.extract_aligned_pointer_as_index %{{.*}} : memref<1x4xf32, strided<[8, 1]>>
// HALF: %[[N0:.*]] = arith.constant 4 : i64
// HALF: call @dhir_comm_bcast({{.*}}, %[[N0]], %{{.*}})
// HALF: memref.extract_aligned_pointer_as_index %{{.*}} : memref<1x4xf32, strided<[8, 1], offset: 8>>
// HALF: %[[N1:.*]] = arith.constant 4 : i64
// HALF: call @dhir_comm_bcast({{.*}}, %[[N1]], %{{.*}})
// HALF-NOT: call

// Controls: one broadcast half row, and two that are not adjacent.
// The other node's half row only goes to node 0.
// ONE: memref.extract_aligned_pointer_as_index %{{.*}} : memref<1x4xf32, strided<[8, 1]>>
// ONE: call @dhir_comm_bcast(
// ONE: mpi.send({{.*}} : memref<1x4xf32, strided<[8, 1], offset: 8>>
// ONE-NOT: call
// NONADJ: memref.extract_aligned_pointer_as_index %{{.*}} : memref<1x4xf32, strided<[8, 1]>>
// NONADJ: call @dhir_comm_bcast(
// NONADJ: memref.extract_aligned_pointer_as_index %{{.*}} : memref<1x4xf32, strided<[8, 1], offset: 16>>
// NONADJ: call @dhir_comm_bcast(
// NONADJ-NOT: call

// Two full adjacent rows are merged into one region.
// FULL: %[[M:.*]] = memref.subview %arg0[0, 0] [2, 8] [1, 1] : memref<4x8xf32> to memref<2x8xf32, strided<[8, 1]>>
// FULL: memref.extract_aligned_pointer_as_index %[[M]]
// FULL: %[[COUNTS:.*]] = llvm.mlir.addressof @__dhir_node_counts_8_8 :
// FULL: call @dhir_comm_allgather(%{{.*}}, %{{.*}}, %[[COUNTS]], %{{.*}}, %{{.*}})
// FULL-NOT: call

//--- half_rows.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
#node1 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node1", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0, #node1]} {
  func.func @rows(%o: memref<4x8xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %one = arith.constant 1.0 : f32
    %s0 = memref.subview %o[0, 0] [1, 4] [1, 1] : memref<4x8xf32> to memref<1x4xf32, strided<[8, 1]>>
    %t0 = "dhir.task"(%s0, %o) <{operandSegmentSizes = array<i32: 0, 1, 1, 0>, outRanges = array<i64: 0, 1>, target = #node0}> ({
    ^bb0(%a: memref<1x4xf32, strided<[8, 1]>>):
      scf.for %i = %c0 to %c4 step %c1 {
        memref.store %one, %s0[%c0, %i] : memref<1x4xf32, strided<[8, 1]>>
      }
      "dhir.yield"() : () -> ()
    }) {name = "0", needBroadcast = true, partitioned = true, repId = 1 : i64} : (memref<1x4xf32, strided<[8, 1]>>, memref<4x8xf32>) -> !dhir.taskref
    %s1 = memref.subview %o[1, 0] [1, 4] [1, 1] : memref<4x8xf32> to memref<1x4xf32, strided<[8, 1], offset: 8>>
    %t1 = "dhir.task"(%s1, %o) <{operandSegmentSizes = array<i32: 0, 1, 1, 0>, outRanges = array<i64: 1, 2>, target = #node1}> ({
    ^bb0(%a: memref<1x4xf32, strided<[8, 1], offset: 8>>):
      scf.for %i = %c0 to %c4 step %c1 {
        memref.store %one, %s1[%c0, %i] : memref<1x4xf32, strided<[8, 1], offset: 8>>
      }
      "dhir.yield"() : () -> ()
    }) {name = "1", needBroadcast = true, partitioned = true, repId = 1 : i64} : (memref<1x4xf32, strided<[8, 1], offset: 8>>, memref<4x8xf32>) -> !dhir.taskref
    return
  }
}

//--- one_bcast.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
#node1 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node1", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0, #node1]} {
  func.func @rows(%o: memref<4x8xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %one = arith.constant 1.0 : f32
    %s0 = memref.subview %o[0, 0] [1, 4] [1, 1] : memref<4x8xf32> to memref<1x4xf32, strided<[8, 1]>>
    %t0 = "dhir.task"(%s0, %o) <{operandSegmentSizes = array<i32: 0, 1, 1, 0>, outRanges = array<i64: 0, 1>, target = #node0}> ({
    ^bb0(%a: memref<1x4xf32, strided<[8, 1]>>):
      scf.for %i = %c0 to %c4 step %c1 {
        memref.store %one, %s0[%c0, %i] : memref<1x4xf32, strided<[8, 1]>>
      }
      "dhir.yield"() : () -> ()
    }) {name = "0", needBroadcast = true, partitioned = true, repId = 1 : i64} : (memref<1x4xf32, strided<[8, 1]>>, memref<4x8xf32>) -> !dhir.taskref
    %s1 = memref.subview %o[1, 0] [1, 4] [1, 1] : memref<4x8xf32> to memref<1x4xf32, strided<[8, 1], offset: 8>>
    %t1 = "dhir.task"(%s1, %o) <{operandSegmentSizes = array<i32: 0, 1, 1, 0>, outRanges = array<i64: 1, 2>, target = #node1}> ({
    ^bb0(%a: memref<1x4xf32, strided<[8, 1], offset: 8>>):
      scf.for %i = %c0 to %c4 step %c1 {
        memref.store %one, %s1[%c0, %i] : memref<1x4xf32, strided<[8, 1], offset: 8>>
      }
      "dhir.yield"() : () -> ()
    }) {name = "1", needBroadcast = false, partitioned = true, repId = 1 : i64} : (memref<1x4xf32, strided<[8, 1], offset: 8>>, memref<4x8xf32>) -> !dhir.taskref
    return
  }
}

//--- nonadjacent.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
#node1 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node1", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0, #node1]} {
  func.func @rows(%o: memref<4x8xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %one = arith.constant 1.0 : f32
    %s0 = memref.subview %o[0, 0] [1, 4] [1, 1] : memref<4x8xf32> to memref<1x4xf32, strided<[8, 1]>>
    %t0 = "dhir.task"(%s0, %o) <{operandSegmentSizes = array<i32: 0, 1, 1, 0>, outRanges = array<i64: 0, 1>, target = #node0}> ({
    ^bb0(%a: memref<1x4xf32, strided<[8, 1]>>):
      scf.for %i = %c0 to %c4 step %c1 {
        memref.store %one, %s0[%c0, %i] : memref<1x4xf32, strided<[8, 1]>>
      }
      "dhir.yield"() : () -> ()
    }) {name = "0", needBroadcast = true, partitioned = true, repId = 1 : i64} : (memref<1x4xf32, strided<[8, 1]>>, memref<4x8xf32>) -> !dhir.taskref
    %s1 = memref.subview %o[2, 0] [1, 4] [1, 1] : memref<4x8xf32> to memref<1x4xf32, strided<[8, 1], offset: 16>>
    %t1 = "dhir.task"(%s1, %o) <{operandSegmentSizes = array<i32: 0, 1, 1, 0>, outRanges = array<i64: 2, 3>, target = #node1}> ({
    ^bb0(%a: memref<1x4xf32, strided<[8, 1], offset: 16>>):
      scf.for %i = %c0 to %c4 step %c1 {
        memref.store %one, %s1[%c0, %i] : memref<1x4xf32, strided<[8, 1], offset: 16>>
      }
      "dhir.yield"() : () -> ()
    }) {name = "1", needBroadcast = true, partitioned = true, repId = 1 : i64} : (memref<1x4xf32, strided<[8, 1], offset: 16>>, memref<4x8xf32>) -> !dhir.taskref
    return
  }
}

//--- full_rows.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
#node1 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node1", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0, #node1]} {
  func.func @rows(%o: memref<4x8xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 8 : index
    %one = arith.constant 1.0 : f32
    %s0 = memref.subview %o[0, 0] [1, 8] [1, 1] : memref<4x8xf32> to memref<1x8xf32, strided<[8, 1]>>
    %t0 = "dhir.task"(%s0, %o) <{operandSegmentSizes = array<i32: 0, 1, 1, 0>, outRanges = array<i64: 0, 1>, target = #node0}> ({
    ^bb0(%a: memref<1x8xf32, strided<[8, 1]>>):
      scf.for %i = %c0 to %c4 step %c1 {
        memref.store %one, %s0[%c0, %i] : memref<1x8xf32, strided<[8, 1]>>
      }
      "dhir.yield"() : () -> ()
    }) {name = "0", needBroadcast = true, partitioned = true, repId = 1 : i64} : (memref<1x8xf32, strided<[8, 1]>>, memref<4x8xf32>) -> !dhir.taskref
    %s1 = memref.subview %o[1, 0] [1, 8] [1, 1] : memref<4x8xf32> to memref<1x8xf32, strided<[8, 1], offset: 8>>
    %t1 = "dhir.task"(%s1, %o) <{operandSegmentSizes = array<i32: 0, 1, 1, 0>, outRanges = array<i64: 1, 2>, target = #node1}> ({
    ^bb0(%a: memref<1x8xf32, strided<[8, 1], offset: 8>>):
      scf.for %i = %c0 to %c4 step %c1 {
        memref.store %one, %s1[%c0, %i] : memref<1x8xf32, strided<[8, 1], offset: 8>>
      }
      "dhir.yield"() : () -> ()
    }) {name = "1", needBroadcast = true, partitioned = true, repId = 1 : i64} : (memref<1x8xf32, strided<[8, 1], offset: 8>>, memref<4x8xf32>) -> !dhir.taskref
    return
  }
}
