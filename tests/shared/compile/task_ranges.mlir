// REQUIRES: tier0
// The last operand segment is an interval, never a pair of body arguments.
// RUN: split-file %s %t
// RUN: %dhir_opt %t/valid.mlir | %dhir_opt | FileCheck %s
// RUN: %dhir_opt %t/invalid.mlir --split-input-file --verify-diagnostics
// RUN: not %dhir_opt %t/legacy.mlir 2>&1 | FileCheck %s --check-prefix=LEGACY
// CHECK: "dhir.task"(%arg0, %arg0, %arg1, %arg2)
// CHECK-SAME: operandSegmentSizes = array<i32: 0, 1, 1, 2>
// CHECK-SAME: outputPartitionDims = array<i64: 0>
// CHECK: ^bb0(%{{.*}}: memref<8xf32>)
// LEGACY: error:
// LEGACY-SAME: operandSegmentSizes

//--- valid.mlir
#n = #dlti.target_device_spec<"node_id" = "node0">
func.func @dynamic(%a: memref<8xf32>, %lo: index, %hi: index) {
  %t = "dhir.task"(%a, %a, %lo, %hi) <{target = #n, operandSegmentSizes = array<i32: 0, 1, 1, 2>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 0, 0>}> ({
  ^bb0(%out: memref<8xf32>):
    "dhir.yield"() : () -> ()
  }) : (memref<8xf32>, memref<8xf32>, index, index) -> !dhir.taskref
  return
}

//--- invalid.mlir
#n = #dlti.target_device_spec<"node_id" = "node0">
func.func @missing_end(%a: memref<8xf32>, %lo: index) {
  // expected-error @+1 {{requires zero or two range operands}}
  %t = "dhir.task"(%a, %a, %lo) <{target = #n, operandSegmentSizes = array<i32: 0, 1, 1, 1>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 0, 0>}> ({
    "dhir.yield"() : () -> ()
  }) : (memref<8xf32>, memref<8xf32>, index) -> !dhir.taskref
  return
}
// -----
#n = #dlti.target_device_spec<"node_id" = "node0">
func.func @two_ranges(%a: memref<8xf32>, %lo: index, %hi: index) {
  // expected-error @+1 {{runtime endpoints require outRanges = [0, 0]}}
  %t = "dhir.task"(%a, %a, %lo, %hi) <{target = #n, operandSegmentSizes = array<i32: 0, 1, 1, 2>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 1, 2>}> ({
    "dhir.yield"() : () -> ()
  }) : (memref<8xf32>, memref<8xf32>, index, index) -> !dhir.taskref
  return
}
// -----
#n = #dlti.target_device_spec<"node_id" = "node0">
func.func @bad_axis(%a: memref<8xf32>) {
  // expected-error @+1 {{invalid output partition dimension}}
  %t = "dhir.task"(%a, %a) <{target = #n, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: 1>, outRanges = array<i64: 0, 4>}> ({
    "dhir.yield"() : () -> ()
  }) : (memref<8xf32>, memref<8xf32>) -> !dhir.taskref
  return
}

//--- legacy.mlir
#n = #dlti.target_device_spec<"node_id" = "node0">
func.func @old() {
  %t = "dhir.task"() <{target = #n, operandSegmentSizes = array<i32: 0, 0, 0>, outRanges = array<i64: 0, 0>}> ({
    "dhir.yield"() : () -> ()
  }) : () -> !dhir.taskref
  return
}
