// REQUIRES: tier0
// DHIR-CATEGORY: negative-check
// The optional attributes of dhir.task have types, and localOutputs,
// broadcastOutputs, deferredOutputs and overwrittenOutputs hold distinct indices
// of outputs. No output is in localOutputs and in one of the next two: it would
// silently not be sent. sendRows names rows that the task wrote. Before,
// dhir-to-mpi took a value of another type
// as absent, so that `needBroadcast = "true"` (a string) meant no broadcast and
// wrong results on the other nodes, and ignored an index past the outputs.
// RUN: split-file %s %t
// RUN: %dhir_opt %t/bad.mlir --split-input-file --verify-diagnostics
// RUN: %dhir_opt %t/ok.mlir | FileCheck %s
// RUN: not %dhir_opt %t/lower.mlir %configs/system_config_2_cpu.json --mpi-impl=openmpi --std-to-dhir --dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=LOWER

// CHECK: "dhir.task"
// CHECK-SAME: localOutputs = array<i64: 0>, name = "0", needBroadcast = true
// CHECK-SAME: partitioned = false
// CHECK: func.func @two(
// CHECK: broadcastOutputs = array<i64: 1>, localOutputs = array<i64: 0>
// LOWER: error: 'dhir.task' op attribute 'needBroadcast' failed to satisfy constraint: bool attribute

//--- ok.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
  %t = "dhir.task"(%i, %o) <{operandSegmentSizes = array<i32: 1, 1, 0>, outRanges = array<i64: 0, 4>, target = #node0, partitioned = false}> ({
    "dhir.yield"() : () -> ()
  }) {name = "0", needBroadcast = true, localOutputs = array<i64: 0>} : (memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

// Different outputs may be in the two lists.
func.func @two(%i: memref<4xf32>, %o: memref<4xf32>, %p: memref<4xf32>) {
  %t = "dhir.task"(%i, %o, %p) <{operandSegmentSizes = array<i32: 1, 2, 0>, outRanges = array<i64: 0, 4>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) {localOutputs = array<i64: 0>, broadcastOutputs = array<i64: 1>} : (memref<4xf32>, memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

//--- lower.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
  %t = "dhir.task"(%i, %o) <{operandSegmentSizes = array<i32: 1, 1, 0>, outRanges = array<i64: 0, 4>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) {needBroadcast = "true"} : (memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

//--- bad.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
  // expected-error @below {{'dhir.task' op attribute 'needBroadcast' failed to satisfy constraint: bool attribute}}
  %t = "dhir.task"(%i, %o) <{operandSegmentSizes = array<i32: 1, 1, 0>, outRanges = array<i64: 0, 4>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) {needBroadcast = "true"} : (memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

// -----

// The same, written among the op's properties.
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
  // expected-error @below {{'dhir.task' op attribute 'needBroadcast' failed to satisfy constraint: bool attribute}}
  %t = "dhir.task"(%i, %o) <{operandSegmentSizes = array<i32: 1, 1, 0>, outRanges = array<i64: 0, 4>, target = #node0, needBroadcast = "true"}> ({
    "dhir.yield"() : () -> ()
  }) {} : (memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

// -----

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
  // expected-error @below {{'dhir.task' op attribute 'partitioned' failed to satisfy constraint: bool attribute}}
  %t = "dhir.task"(%i, %o) <{operandSegmentSizes = array<i32: 1, 1, 0>, outRanges = array<i64: 0, 4>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) {partitioned = 0 : i64} : (memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

// -----

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
  // expected-error @below {{'dhir.task' op attribute 'name' failed to satisfy constraint: string attribute}}
  %t = "dhir.task"(%i, %o) <{operandSegmentSizes = array<i32: 1, 1, 0>, outRanges = array<i64: 0, 4>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) {name = 0 : i64} : (memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

// -----

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
  // expected-error @below {{'dhir.task' op attribute 'localOutputs' failed to satisfy constraint: i64 dense array attribute}}
  %t = "dhir.task"(%i, %o) <{operandSegmentSizes = array<i32: 1, 1, 0>, outRanges = array<i64: 0, 4>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) {localOutputs = [0]} : (memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

// -----

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
  // expected-error @below {{'dhir.task' op 'localOutputs' entry 1 is not the index of one of its 1 outputs}}
  %t = "dhir.task"(%i, %o) <{operandSegmentSizes = array<i32: 1, 1, 0>, outRanges = array<i64: 0, 4>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) {localOutputs = array<i64: 0, 1>} : (memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

// -----

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
  // expected-error @below {{'dhir.task' op 'localOutputs' entry -1 is not the index of one of its 1 outputs}}
  %t = "dhir.task"(%i, %o) <{operandSegmentSizes = array<i32: 1, 1, 0>, outRanges = array<i64: 0, 4>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) {localOutputs = array<i64: -1>} : (memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

// -----

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
  // expected-error @below {{'dhir.task' op 'localOutputs' has output 0 twice}}
  %t = "dhir.task"(%i, %o) <{operandSegmentSizes = array<i32: 1, 1, 0>, outRanges = array<i64: 0, 4>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) {localOutputs = array<i64: 0, 0>} : (memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

// -----

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
  // expected-error @below {{'dhir.task' op attribute 'overwrittenOutputs' failed to satisfy constraint: i64 dense array attribute}}
  %t = "dhir.task"(%i, %o) <{operandSegmentSizes = array<i32: 1, 1, 0>, outRanges = array<i64: 0, 4>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) {overwrittenOutputs = [0]} : (memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

// -----

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
  // expected-error @below {{'dhir.task' op 'overwrittenOutputs' entry 1 is not the index of one of its 1 outputs}}
  %t = "dhir.task"(%i, %o) <{operandSegmentSizes = array<i32: 1, 1, 0>, outRanges = array<i64: 0, 4>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) {overwrittenOutputs = array<i64: 0, 1>} : (memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

// -----

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
  // expected-error @below {{'dhir.task' op 'overwrittenOutputs' has output 0 twice}}
  %t = "dhir.task"(%i, %o) <{operandSegmentSizes = array<i32: 1, 1, 0>, outRanges = array<i64: 0, 4>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) {overwrittenOutputs = array<i64: 0, 0>} : (memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

// -----

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>, %p: memref<4xf32>) {
  // expected-error @below {{'dhir.task' op attribute 'broadcastOutputs' failed to satisfy constraint: i64 dense array attribute}}
  %t = "dhir.task"(%i, %o, %p) <{operandSegmentSizes = array<i32: 1, 2, 0>, outRanges = array<i64: 0, 4>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) {broadcastOutputs = [0]} : (memref<4xf32>, memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

// -----

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>, %p: memref<4xf32>) {
  // expected-error @below {{'dhir.task' op 'broadcastOutputs' entry 2 is not the index of one of its 2 outputs}}
  %t = "dhir.task"(%i, %o, %p) <{operandSegmentSizes = array<i32: 1, 2, 0>, outRanges = array<i64: 0, 4>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) {broadcastOutputs = array<i64: 0, 2>} : (memref<4xf32>, memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

// -----

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>, %p: memref<4xf32>) {
  // expected-error @below {{'dhir.task' op 'broadcastOutputs' has output 1 twice}}
  %t = "dhir.task"(%i, %o, %p) <{operandSegmentSizes = array<i32: 1, 2, 0>, outRanges = array<i64: 0, 4>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) {broadcastOutputs = array<i64: 1, 1>} : (memref<4xf32>, memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

// -----

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>, %p: memref<4xf32>) {
  // expected-error @below {{'dhir.task' op has output 1 in both 'localOutputs' and 'broadcastOutputs'}}
  %t = "dhir.task"(%i, %o, %p) <{operandSegmentSizes = array<i32: 1, 2, 0>, outRanges = array<i64: 0, 4>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) {localOutputs = array<i64: 0, 1>, broadcastOutputs = array<i64: 1>} : (memref<4xf32>, memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

// -----

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
  // expected-error @below {{'dhir.task' op 'deferredOutputs' entry 1 is not the index of one of its 1 outputs}}
  %t = "dhir.task"(%i, %o, %o) <{operandSegmentSizes = array<i32: 1, 1, 1>, outRanges = array<i64: 1, 4>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) {deferredOutputs = array<i64: 1>} : (memref<4xf32>, memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

// -----

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
  // expected-error @below {{'dhir.task' op has output 0 in both 'localOutputs' and 'deferredOutputs'}}
  %t = "dhir.task"(%i, %o, %o) <{operandSegmentSizes = array<i32: 1, 1, 1>, outRanges = array<i64: 1, 4>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) {localOutputs = array<i64: 0>, deferredOutputs = array<i64: 0>} : (memref<4xf32>, memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

// -----

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
  // expected-error @below {{'dhir.task' op has 'deferredOutputs', which need one 'actualBuffer' for each of its 1 outputs, not 0}}
  %t = "dhir.task"(%i, %o) <{operandSegmentSizes = array<i32: 1, 1, 0>, outRanges = array<i64: 1, 4>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) {deferredOutputs = array<i64: 0>} : (memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

// -----

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
  // expected-error @below {{'dhir.task' op has 'sendRows', which name rows of its 'outRanges', but is not partitioned}}
  %t = "dhir.task"(%i, %o, %o) <{operandSegmentSizes = array<i32: 1, 1, 1>, outRanges = array<i64: 1, 4>, target = #node0, partitioned = false}> ({
    "dhir.yield"() : () -> ()
  }) {sendRows = array<i64: 0, 1, 1, 2>} : (memref<4xf32>, memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

// -----

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
  // expected-error @below {{'dhir.task' op needs four numbers for each message of 'sendRows': output, node, first row, end}}
  %t = "dhir.task"(%i, %o, %o) <{operandSegmentSizes = array<i32: 1, 1, 1>, outRanges = array<i64: 1, 4>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) {sendRows = array<i64: 0, 1, 1>} : (memref<4xf32>, memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

// -----

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
  // expected-error @below {{'dhir.task' op 'sendRows' entry 1 is not the index of one of its 1 outputs}}
  %t = "dhir.task"(%i, %o, %o) <{operandSegmentSizes = array<i32: 1, 1, 1>, outRanges = array<i64: 1, 4>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) {sendRows = array<i64: 1, 1, 1, 2>} : (memref<4xf32>, memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

// -----

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
  // expected-error @below {{'dhir.task' op 'sendRows' names a node -1 below 0}}
  %t = "dhir.task"(%i, %o, %o) <{operandSegmentSizes = array<i32: 1, 1, 1>, outRanges = array<i64: 1, 4>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) {sendRows = array<i64: 0, -1, 1, 2>} : (memref<4xf32>, memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

// -----

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
  // expected-error @below {{'dhir.task' op 'sendRows' has the rows [0, 2), which are not in 'outRanges' [1, 4)}}
  %t = "dhir.task"(%i, %o, %o) <{operandSegmentSizes = array<i32: 1, 1, 1>, outRanges = array<i64: 1, 4>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) {sendRows = array<i64: 0, 1, 0, 2>} : (memref<4xf32>, memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}

// -----

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
  // expected-error @below {{'dhir.task' op 'sendRows' has the rows [3, 5), which are not in 'outRanges' [1, 4)}}
  %t = "dhir.task"(%i, %o, %o) <{operandSegmentSizes = array<i32: 1, 1, 1>, outRanges = array<i64: 1, 4>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) {sendRows = array<i64: 0, 1, 1, 2, 0, 1, 3, 5>} : (memref<4xf32>, memref<4xf32>, memref<4xf32>) -> !dhir.taskref
  return
}
