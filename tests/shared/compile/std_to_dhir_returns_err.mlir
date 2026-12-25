// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// A function that holds DHIR ops and returns values is rejected: dhir.schedule
// has no results, so they would be lost.

// RUN: not %dhir_opt %s --split-input-file --convert-std-to-dhir 2>&1 | FileCheck %s
// RUN: not %dhir_opt %s %config_4_cpu --split-input-file --std-to-dhir 2>&1 | FileCheck %s

// CHECK: error: std-to-dhir cannot convert 'scalar', which returns values
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @scalar(%x: f32) -> f32 {
  %task = "dhir.task"() <{operandSegmentSizes = array<i32: 0, 0, 0, 0>, outRanges = array<i64: 0, 0>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) : () -> !dhir.taskref
  return %x : f32
}

// -----

// CHECK: error: std-to-dhir cannot convert 'buffer', which returns values
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @buffer(%x: memref<4xf32>) -> memref<4xf32> {
  %task = "dhir.task"() <{operandSegmentSizes = array<i32: 0, 0, 0, 0>, outRanges = array<i64: 0, 0>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) : () -> !dhir.taskref
  return %x : memref<4xf32>
}
