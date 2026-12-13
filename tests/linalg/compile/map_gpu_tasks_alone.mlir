// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// dhir-map-gpu-tasks runs on its own, on a module that has no gpu ops yet, and
// finds a target's GPUs by key, whatever the order of its entries.

// RUN: %dhir_opt %s --dhir-map-gpu-tasks | FileCheck %s

// CHECK-LABEL: func.func @gpu(
// CHECK: scf.parallel
// CHECK: mapping = [#gpu.loop_dim_map<processor = block_x,
// CHECK-LABEL: func.func @gpu_count_first(
// CHECK: scf.parallel
// CHECK: mapping = [#gpu.loop_dim_map<processor = block_x,
// CHECK-LABEL: func.func @cpu(
// CHECK-NOT: mapping

#gpu_node = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 1 : i32, "gpu_arch" = ["sm_61"], "gpu_id" = [0 : i32]>
#gpu_count_first = #dlti.target_device_spec<"gpu_count" = 1 : i32, "type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node1">
#cpu_node = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node2", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>

func.func @gpu(%m: memref<4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %t = "dhir.task"(%m) <{inpRanges = array<i64>, operandSegmentSizes = array<i32: 0, 1, 0>, outRanges = array<i64: 0, 4>, target = #gpu_node}> ({
  ^bb0(%a: memref<4xf32>):
    scf.parallel (%i) = (%c0) to (%c4) step (%c1) {
      scf.reduce
    }
    "dhir.yield"() : () -> ()
  }) : (memref<4xf32>) -> !dhir.taskref
  return
}

func.func @gpu_count_first(%m: memref<4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %t = "dhir.task"(%m) <{inpRanges = array<i64>, operandSegmentSizes = array<i32: 0, 1, 0>, outRanges = array<i64: 0, 4>, target = #gpu_count_first}> ({
  ^bb0(%a: memref<4xf32>):
    scf.parallel (%i) = (%c0) to (%c4) step (%c1) {
      scf.reduce
    }
    "dhir.yield"() : () -> ()
  }) : (memref<4xf32>) -> !dhir.taskref
  return
}

func.func @cpu(%m: memref<4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %t = "dhir.task"(%m) <{inpRanges = array<i64>, operandSegmentSizes = array<i32: 0, 1, 0>, outRanges = array<i64: 0, 4>, target = #cpu_node}> ({
  ^bb0(%a: memref<4xf32>):
    scf.parallel (%i) = (%c0) to (%c4) step (%c1) {
      scf.reduce
    }
    "dhir.yield"() : () -> ()
  }) : (memref<4xf32>) -> !dhir.taskref
  return
}
