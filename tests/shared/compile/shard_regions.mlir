// REQUIRES: tier0
// The shard slice must be a unit-stride slab in *logical* coordinates.
// Exercise dimensions and strides independently of the MVT interval checks.
// RUN: %dhir_opt %s --split-input-file --verify-diagnostics

#n = #dlti.target_device_spec<"node_id" = "node0">
func.func @empty(%a: memref<8x4xi32>) {
  %v = memref.subview %a[4, 0] [0, 4] [1, 1] : memref<8x4xi32> to memref<0x4xi32, strided<[4, 1], offset: 16>>
  %t = "dhir.task"(%v, %a) <{target = #n, shardGroup = 1 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 4, 4>}> ({
    "dhir.yield"() : () -> ()
  }) {repId = 1 : i64} : (memref<0x4xi32, strided<[4, 1], offset: 16>>, memref<8x4xi32>) -> !dhir.taskref
  return
}
// -----
#n = #dlti.target_device_spec<"node_id" = "node0">
func.func @wrong_stride(%a: memref<8xi32>) {
  %v = memref.subview %a[1] [3] [2] : memref<8xi32> to memref<3xi32, strided<[2], offset: 1>>
  // expected-error @+1 {{region mismatch}}
  %t = "dhir.task"(%v, %a) <{target = #n, shardGroup = 1 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 1, 4>}> ({
    "dhir.yield"() : () -> ()
  }) {repId = 1 : i64} : (memref<3xi32, strided<[2], offset: 1>>, memref<8xi32>) -> !dhir.taskref
  return
}
// -----
#n = #dlti.target_device_spec<"node_id" = "node0">
func.func @wrong_axis(%a: memref<8x8xi32>) {
  %v = memref.subview %a[0, 4] [8, 4] [1, 1] : memref<8x8xi32> to memref<8x4xi32, strided<[8, 1], offset: 4>>
  // expected-error @+1 {{region mismatch}}
  %t = "dhir.task"(%v, %a) <{target = #n, shardGroup = 1 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 4, 8>}> ({
    "dhir.yield"() : () -> ()
  }) {repId = 1 : i64} : (memref<8x4xi32, strided<[8, 1], offset: 4>>, memref<8x8xi32>) -> !dhir.taskref
  return
}
// -----
#n = #dlti.target_device_spec<"node_id" = "node0">
func.func @missing_column(%a: memref<8x4xi32>) {
  %v = memref.subview %a[4, 0] [4, 3] [1, 1] : memref<8x4xi32> to memref<4x3xi32, strided<[4, 1], offset: 16>>
  // expected-error @+1 {{region mismatch}}
  %t = "dhir.task"(%v, %a) <{target = #n, shardGroup = 1 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 4, 8>}> ({
    "dhir.yield"() : () -> ()
  }) {repId = 1 : i64} : (memref<4x3xi32, strided<[4, 1], offset: 16>>, memref<8x4xi32>) -> !dhir.taskref
  return
}
// -----
#n = #dlti.target_device_spec<"node_id" = "node0">
func.func @dynamic(%a: memref<?xi32>, %lo: index, %hi: index) {
  %length = arith.subi %hi, %lo : index
  %v = memref.subview %a[%lo] [%length] [1] : memref<?xi32> to memref<?xi32, strided<[1], offset: ?>>
  %t = "dhir.task"(%v, %a, %lo, %hi) <{target = #n, shardGroup = 1 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 2>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 0, 0>}> ({
    "dhir.yield"() : () -> ()
  }) {repId = 1 : i64} : (memref<?xi32, strided<[1], offset: ?>>, memref<?xi32>, index, index) -> !dhir.taskref
  return
}
// -----
#n = #dlti.target_device_spec<"node_id" = "node0">
func.func @bad_dynamic_extent(%a: memref<?xi32>, %lo: index, %hi: index) {
  %one = arith.constant 1 : index
  %length = arith.subi %hi, %lo : index
  %too_long = arith.addi %length, %one : index
  %v = memref.subview %a[%lo] [%too_long] [1] : memref<?xi32> to memref<?xi32, strided<[1], offset: ?>>
  // expected-error @+1 {{region mismatch}}
  %t = "dhir.task"(%v, %a, %lo, %hi) <{target = #n, shardGroup = 1 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 2>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 0, 0>}> ({
    "dhir.yield"() : () -> ()
  }) {repId = 1 : i64} : (memref<?xi32, strided<[1], offset: ?>>, memref<?xi32>, index, index) -> !dhir.taskref
  return
}
// -----
#n = #dlti.target_device_spec<"node_id" = "node0">
func.func @bad_absolute_range(%a: memref<8xi32>) {
  // The whole operand is large enough, but the loop writes element 4.
  // expected-error @+1 {{region mismatch}}
  %t = "dhir.task"(%a, %a) <{target = #n, shardGroup = 1 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 5, 8>}> ({
    %four = arith.constant 4 : index
    %eight = arith.constant 8 : index
    %one = arith.constant 1 : index
    %zero = arith.constant 0 : i32
    scf.for %i = %four to %eight step %one {
      memref.store %zero, %a[%i] : memref<8xi32>
    }
    "dhir.yield"() : () -> ()
  }) {repId = 1 : i64} : (memref<8xi32>, memref<8xi32>) -> !dhir.taskref
  return
}
