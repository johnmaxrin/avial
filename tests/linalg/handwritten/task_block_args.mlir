// REQUIRES: tier1, mpi
// DHIR-CATEGORY: depgraph-regression (task bodies that use their arguments).
// A dhir.task body may name its inputs and outputs through its arguments,
// one per input and output. Each of these hand-written tasks, on its own node,
// doubles half of %in into its half of %out through them; the second reads
// %in directly as well, while it writes through its argument. Before, the
// lowering left the cloned bodies using the erased tasks' arguments.
// The input is already bufferized DHIR, which buffer deallocation (in
// dhir-bufferize) does not accept, so DHIR_BUFFERIZE_FLAGS replaces
// --dhir-bufferize with a flag that runs no pass: the stage only re-prints it.
// RUN: env DHIR_BUFFERIZE_FLAGS=--mlir-disable-threading %run_mpi %s --driver %S/task_block_args_driver.c --np 2 --config %configs/system_config_2_cpu.json

// The #node specs must be exactly what dhir-attach-topology writes for
// system_config_2_cpu.json: task targets are matched to its devices by equality.
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.000000e+00 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
#node1 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.000000e+00 : f32, "node_id" = "node1", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @task_block_args(%in: memref<4xf32>, %out: memref<4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %two = arith.constant 2.0 : f32
  %s0 = memref.subview %out[0] [2] [1] : memref<4xf32> to memref<2xf32, strided<[1]>>
  %t0 = "dhir.task"(%in, %s0, %out) <{inpRanges = array<i64>, operandSegmentSizes = array<i32: 1, 1, 1>, outRanges = array<i64: 0, 2>, target = #node0}> ({
  ^bb0(%a: memref<4xf32>, %b: memref<2xf32, strided<[1]>>):
    scf.for %i = %c0 to %c2 step %c1 {
      %x = memref.load %a[%i] : memref<4xf32>
      %y = arith.mulf %x, %two : f32
      memref.store %y, %b[%i] : memref<2xf32, strided<[1]>>
    }
    "dhir.yield"() : () -> ()
  }) {name = "0", needBroadcast = false, partitioned = true, repId = 1 : i64} : (memref<4xf32>, memref<2xf32, strided<[1]>>, memref<4xf32>) -> !dhir.taskref
  %s1 = memref.subview %out[2] [2] [1] : memref<4xf32> to memref<2xf32, strided<[1], offset: 2>>
  %t1 = "dhir.task"(%in, %s1, %out) <{inpRanges = array<i64>, operandSegmentSizes = array<i32: 1, 1, 1>, outRanges = array<i64: 2, 4>, target = #node1}> ({
  ^bb0(%a: memref<4xf32>, %b: memref<2xf32, strided<[1], offset: 2>>):
    scf.for %i = %c0 to %c2 step %c1 {
      %j = arith.addi %i, %c2 : index
      %x = memref.load %in[%j] : memref<4xf32>
      %y = arith.mulf %x, %two : f32
      memref.store %y, %b[%i] : memref<2xf32, strided<[1], offset: 2>>
    }
    "dhir.yield"() : () -> ()
  }) {name = "1", needBroadcast = false, partitioned = true, repId = 1 : i64} : (memref<4xf32>, memref<2xf32, strided<[1], offset: 2>>, memref<4xf32>) -> !dhir.taskref
  return
}
