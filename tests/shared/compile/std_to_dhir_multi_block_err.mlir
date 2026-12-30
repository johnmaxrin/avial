// REQUIRES: tier0
// DHIR-CATEGORY: negative-check
// A function that holds DHIR ops and whose body has more than one block is
// rejected: dhir.schedule holds a single block, and the function's other blocks
// would be lost.

// RUN: %dhir_opt %s --convert-std-to-dhir --verify-diagnostics

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>

// expected-error @below {{std-to-dhir cannot convert 'two_blocks', which has 2 blocks}}
func.func @two_blocks(%a: memref<4xf32>) {
  %task = "dhir.task"() <{operandSegmentSizes = array<i32: 0, 0, 0, 0>, outRanges = array<i64: 0, 0>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) : () -> !dhir.taskref
  %c0 = arith.constant 0 : index
  %one = arith.constant 1.0 : f32
  cf.br ^bb1
^bb1:
  memref.store %one, %a[%c0] : memref<4xf32>
  return
}
