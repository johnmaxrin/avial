// REQUIRES: tier0
// RUN: not %dhir_opt %s --convert-std-to-dhir --convert-dhir-to-mpi 2>&1 | FileCheck %s
// Neither an unrelated actualBuffer nor an overwrite claim expands the interval.
// CHECK: region mismatch for output 0: cannot prove store inside outRanges
#n = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#n]} {
  func.func @wrong_row(%a: memref<4xi32>, %b: memref<4xi32>) {
    %c0 = arith.constant 0 : index
    %one = arith.constant 1 : i32
    %t = "dhir.task"(%a, %b) <{target = #n, operandSegmentSizes = array<i32: 0, 1, 1, 0>, overwrittenOutputs = array<i64: 0>, outRanges = array<i64: 2, 4>}> ({
    ^bb0(%out: memref<4xi32>):
      memref.store %one, %out[%c0] : memref<4xi32>
      "dhir.yield"() : () -> ()
    }) : (memref<4xi32>, memref<4xi32>) -> !dhir.taskref
    return
  }
}
