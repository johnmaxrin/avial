// REQUIRES: tier0
// DHIR-CATEGORY: depgraph-regression
// A dhir.task body's arguments stand for the task's inputs and outputs: the
// cloned body uses the values they stand for on each rank, the GPU device
// copies on a GPU node. Before, it kept using the erased task's arguments
// ("null operand found").
// RUN: split-file %s %t
// RUN: %dhir_opt %t/cpu.mlir --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s --check-prefix=CPU
// RUN: %dhir_opt %t/gpu.mlir --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s --check-prefix=GPU

//--- cpu.mlir
// CPU-LABEL: func.func @f(%arg0: memref<4xf32>)
// CPU:       scf.if
// CPU-NEXT:    memref.store %{{.*}}, %arg0[%{{.*}}] : memref<4xf32>
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0]} {
  func.func @f(%o: memref<4xf32>) {
    %c0 = arith.constant 0 : index
    %one = arith.constant 1.0 : f32
    %t = "dhir.task"(%o) <{operandSegmentSizes = array<i32: 0, 1, 0, 0>, outRanges = array<i64: 0, 4>, target = #node0}> ({
    ^bb0(%a: memref<4xf32>):
      memref.store %one, %a[%c0] : memref<4xf32>
      "dhir.yield"() : () -> ()
    }) {name = "0", partitioned = false, repId = 1 : i64} : (memref<4xf32>) -> !dhir.taskref
    return
  }
}

//--- gpu.mlir
// GPU-LABEL: func.func @f(%arg0: memref<4xf32>, %arg1: memref<4xf32>)
// GPU:       scf.if
// GPU:         func.call @dhir_gpu_acquire(
// GPU:         %[[OUT:.*]] = memref.reinterpret_cast {{.*}} to memref<4xf32>
// GPU:         func.call @dhir_gpu_acquire(
// GPU:         %[[IN:.*]] = memref.reinterpret_cast {{.*}} to memref<4xf32>
// GPU:         %[[X:.*]] = memref.load %[[IN]][%{{.*}}] : memref<4xf32>
// GPU:         memref.store %[[X]], %[[OUT]][%{{.*}}] : memref<4xf32>
#gpu_node = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 1 : i32, "gpu_arch" = ["sm_61"]>
module attributes {dhir.target_devices = [#gpu_node]} {
  func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
    %c0 = arith.constant 0 : index
    %t = "dhir.task"(%i, %o) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, outRanges = array<i64: 0, 4>, target = #gpu_node}> ({
    ^bb0(%a: memref<4xf32>, %b: memref<4xf32>):
      %x = memref.load %a[%c0] : memref<4xf32>
      memref.store %x, %b[%c0] : memref<4xf32>
      "dhir.yield"() : () -> ()
    }) {name = "0", partitioned = false, repId = 1 : i64} : (memref<4xf32>, memref<4xf32>) -> !dhir.taskref
    return
  }
}
