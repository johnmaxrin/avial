// REQUIRES: tier0
// DHIR-CATEGORY: negative-check
// Only a task's outputs are sent to the other nodes. This task, which can only come from the input, does not list one
// of the buffers it writes: an error on several nodes, where the write would be lost; fine on one.
// RUN: split-file %s %t
// RUN: not %dhir_opt %t/two_nodes.mlir --convert-std-to-dhir --convert-dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=ERR
// RUN: not %dhir_opt %t/cast_slice.mlir --convert-std-to-dhir --convert-dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=ERR
// RUN: %dhir_opt %t/one_node.mlir --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s

// ERR: error: task writes a buffer of type 'memref<8xf32>' that is not one of its outputs, so the other nodes would not receive it

// CHECK-LABEL: func.func @copy_in_task(
// CHECK-COUNT-2: memref.copy

//--- two_nodes.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
#node1 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node1", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0, #node1]} {
  func.func @copy_in_task(%a: memref<8xf32>, %o: memref<8xf32>, %side: memref<8xf32>) {
    %t = "dhir.task"(%a, %o, %o) <{operandSegmentSizes = array<i32: 1, 1, 1, 0>, outRanges = array<i64: 0, 8>, target = #node0}> ({
      memref.copy %a, %o : memref<8xf32> to memref<8xf32>
      memref.copy %a, %side : memref<8xf32> to memref<8xf32>
      "dhir.yield"() : () -> ()
    }) {name = "0", repId = 1 : i64} : (memref<8xf32>, memref<8xf32>, memref<8xf32>) -> !dhir.taskref
    return
  }
}

//--- cast_slice.mlir
// Sharing an allocation with a cast output does not cover writes outside its slice.
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
#node1 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node1", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0, #node1]} {
  func.func @outside(%a: memref<8xf32>) {
    %v = memref.subview %a[0] [4] [1] : memref<8xf32> to memref<4xf32, strided<[1]>>
    %cast = memref.cast %v : memref<4xf32, strided<[1]>> to memref<?xf32, strided<[1]>>
    %t = "dhir.task"(%cast) <{operandSegmentSizes = array<i32: 0, 1, 0, 0>, outRanges = array<i64: 0, 0>, partitioned = false, target = #node0}> ({
      %c6 = arith.constant 6 : index
      %x = arith.constant 1.0 : f32
      memref.store %x, %a[%c6] : memref<8xf32>
      "dhir.yield"() : () -> ()
    }) : (memref<?xf32, strided<[1]>>) -> !dhir.taskref
    return
  }
}

//--- one_node.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0]} {
  func.func @copy_in_task(%a: memref<8xf32>, %o: memref<8xf32>, %side: memref<8xf32>) {
    %t = "dhir.task"(%a, %o, %o) <{operandSegmentSizes = array<i32: 1, 1, 1, 0>, outRanges = array<i64: 0, 8>, target = #node0}> ({
      memref.copy %a, %o : memref<8xf32> to memref<8xf32>
      memref.copy %a, %side : memref<8xf32> to memref<8xf32>
      "dhir.yield"() : () -> ()
    }) {name = "0", repId = 1 : i64} : (memref<8xf32>, memref<8xf32>, memref<8xf32>) -> !dhir.taskref
    return
  }
}
