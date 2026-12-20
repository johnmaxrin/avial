// REQUIRES: tier0
// DHIR-CATEGORY: negative-check
// dhir.task's verifier: a #dlti.target_device_spec target; outRanges =
// [start, end] with 0 <= start <= end; memref outputs and actualBuffers; a
// body with no arguments or one per input and output, of their types; a
// signless integer repId. Before, all of these verified, and failed late or
// crashed in the lowering (e.g. a negative subview size from reversed
// outRanges). A partitioned output that is not a subview must also hold the
// rows outRanges names, which dhir-to-mpi checks before slicing it.
// RUN: split-file %s %t
// RUN: %dhir_opt %t/ok.mlir | FileCheck %s --check-prefix=OK
// RUN: not %dhir_opt %t/reversed.mlir 2>&1 | FileCheck %s --check-prefix=REVERSED
// RUN: not %dhir_opt %t/short.mlir 2>&1 | FileCheck %s --check-prefix=SHORT
// RUN: not %dhir_opt %t/negative.mlir 2>&1 | FileCheck %s --check-prefix=NEGATIVE
// RUN: not %dhir_opt %t/arg_count.mlir 2>&1 | FileCheck %s --check-prefix=ARG_COUNT
// RUN: not %dhir_opt %t/arg_type.mlir 2>&1 | FileCheck %s --check-prefix=ARG_TYPE
// RUN: not %dhir_opt %t/target.mlir 2>&1 | FileCheck %s --check-prefix=TARGET
// RUN: not %dhir_opt %t/rep_id.mlir 2>&1 | FileCheck %s --check-prefix=REP_ID
// RUN: not %dhir_opt %t/output.mlir 2>&1 | FileCheck %s --check-prefix=OUTPUT
// RUN: not %dhir_opt %t/past_end.mlir --convert-std-to-dhir --convert-dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=PAST_END --implicit-check-not="non-negative"

// OK: "dhir.task"
// REVERSED: error: 'dhir.task' op needs 'outRanges' = [start, end] with 0 <= start <= end, not [3, 1]
// SHORT: error: 'dhir.task' op needs 'outRanges' = [start, end] with 0 <= start <= end, not [2]
// NEGATIVE: error: 'dhir.task' op needs 'outRanges' = [start, end] with 0 <= start <= end, not [-1, 2]
// ARG_COUNT: error: 'dhir.task' op has 3 body arguments; expected none or one per input and output (2)
// ARG_TYPE: error: 'dhir.task' op body argument 1 has type 'memref<8xf32>' but the input or output it stands for has type 'memref<4xf32>'
// TARGET: error: 'dhir.task' op needs a #dlti.target_device_spec 'target', not "node0"
// REP_ID: error: 'dhir.task' op needs a signless integer or index 'repId', not 1 : ui32
// OUTPUT: error: 'dhir.task' op has an output of type 'f32', which is not a memref
// PAST_END: error: task's outRanges [2, 6) exceed dimension 0 of its output 'memref<4xf32>'

//--- ok.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0]} {
  func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
    %t = "dhir.task"(%i, %o) <{inpRanges = array<i64>, operandSegmentSizes = array<i32: 1, 1, 0>, outRanges = array<i64: 0, 4>, target = #node0}> ({
    ^bb0(%a: memref<4xf32>, %b: memref<4xf32>):
      "dhir.yield"() : () -> ()
    }) {name = "0", repId = 1 : i64} : (memref<4xf32>, memref<4xf32>) -> !dhir.taskref
    return
  }
}

//--- reversed.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0]} {
  func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
    %t = "dhir.task"(%i, %o) <{inpRanges = array<i64>, operandSegmentSizes = array<i32: 1, 1, 0>, outRanges = array<i64: 3, 1>, target = #node0}> ({
      "dhir.yield"() : () -> ()
    }) {name = "0"} : (memref<4xf32>, memref<4xf32>) -> !dhir.taskref
    return
  }
}

//--- short.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0]} {
  func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
    %t = "dhir.task"(%i, %o) <{inpRanges = array<i64>, operandSegmentSizes = array<i32: 1, 1, 0>, outRanges = array<i64: 2>, target = #node0}> ({
      "dhir.yield"() : () -> ()
    }) {name = "0"} : (memref<4xf32>, memref<4xf32>) -> !dhir.taskref
    return
  }
}

//--- negative.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0]} {
  func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
    %t = "dhir.task"(%i, %o) <{inpRanges = array<i64>, operandSegmentSizes = array<i32: 1, 1, 0>, outRanges = array<i64: -1, 2>, target = #node0}> ({
      "dhir.yield"() : () -> ()
    }) {name = "0"} : (memref<4xf32>, memref<4xf32>) -> !dhir.taskref
    return
  }
}

//--- arg_count.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0]} {
  func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
    %t = "dhir.task"(%i, %o) <{inpRanges = array<i64>, operandSegmentSizes = array<i32: 1, 1, 0>, outRanges = array<i64: 0, 4>, target = #node0}> ({
    ^bb0(%a: memref<4xf32>, %b: memref<4xf32>, %c: i32):
      "dhir.yield"() : () -> ()
    }) {name = "0"} : (memref<4xf32>, memref<4xf32>) -> !dhir.taskref
    return
  }
}

//--- arg_type.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0]} {
  func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
    %t = "dhir.task"(%i, %o) <{inpRanges = array<i64>, operandSegmentSizes = array<i32: 1, 1, 0>, outRanges = array<i64: 0, 4>, target = #node0}> ({
    ^bb0(%a: memref<4xf32>, %b: memref<8xf32>):
      "dhir.yield"() : () -> ()
    }) {name = "0"} : (memref<4xf32>, memref<4xf32>) -> !dhir.taskref
    return
  }
}

//--- target.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0]} {
  func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
    %t = "dhir.task"(%i, %o) <{inpRanges = array<i64>, operandSegmentSizes = array<i32: 1, 1, 0>, outRanges = array<i64: 0, 4>, target = "node0"}> ({
      "dhir.yield"() : () -> ()
    }) {name = "0"} : (memref<4xf32>, memref<4xf32>) -> !dhir.taskref
    return
  }
}

//--- rep_id.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0]} {
  func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
    %t = "dhir.task"(%i, %o) <{inpRanges = array<i64>, operandSegmentSizes = array<i32: 1, 1, 0>, outRanges = array<i64: 0, 4>, target = #node0}> ({
      "dhir.yield"() : () -> ()
    }) {name = "0", repId = 1 : ui32} : (memref<4xf32>, memref<4xf32>) -> !dhir.taskref
    return
  }
}

//--- output.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0]} {
  func.func @f(%i: memref<4xf32>, %o: f32) {
    %t = "dhir.task"(%i, %o) <{inpRanges = array<i64>, operandSegmentSizes = array<i32: 1, 1, 0>, outRanges = array<i64: 0, 4>, target = #node0}> ({
      "dhir.yield"() : () -> ()
    }) {name = "0"} : (memref<4xf32>, f32) -> !dhir.taskref
    return
  }
}

//--- past_end.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0]} {
  func.func @f(%i: memref<4xf32>, %o: memref<4xf32>) {
    %t = "dhir.task"(%i, %o) <{inpRanges = array<i64>, operandSegmentSizes = array<i32: 1, 1, 0>, outRanges = array<i64: 2, 6>, target = #node0}> ({
      "dhir.yield"() : () -> ()
    }) {name = "0"} : (memref<4xf32>, memref<4xf32>) -> !dhir.taskref
    return
  }
}
