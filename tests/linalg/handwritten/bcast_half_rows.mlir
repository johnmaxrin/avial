// REQUIRES: tier1, mpi
// DHIR-CATEGORY: mpi-lowering (broadcast of regions that cannot be merged).
// Node 0 fills the first half of row 0 and node 1 the first half of row 1 of
// a 4x8 buffer; both halves are broadcast. They are adjacent along rows, but
// their union is not contiguous, so each is sent on its own. Before, they were
// merged and the lowering failed. Every rank checks the whole buffer, so a
// transfer of the other halves would show too.
// The input is already bufferized DHIR, which buffer deallocation (in
// dhir-bufferize) does not accept, so DHIR_BUFFERIZE_FLAGS replaces
// --dhir-bufferize with a flag that runs no pass: the stage only re-prints it.
// RUN: env DHIR_BUFFERIZE_FLAGS=--mlir-disable-threading %run_mpi %s --driver %S/bcast_half_rows_driver.c --np 2 --config %configs/system_config_2_cpu.json

// The #node specs must be exactly what dhir-attach-topology writes for
// system_config_2_cpu.json: task targets are matched to its devices by equality.
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.000000e+00 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
#node1 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.000000e+00 : f32, "node_id" = "node1", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @bcast_half_rows(%o: memref<4x8xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %one = arith.constant 1.0 : f32
  %two = arith.constant 2.0 : f32
  %s0 = memref.subview %o[0, 0] [1, 4] [1, 1] : memref<4x8xf32> to memref<1x4xf32, strided<[8, 1]>>
  %t0 = "dhir.task"(%s0, %o) <{inpRanges = array<i64>, operandSegmentSizes = array<i32: 0, 1, 1>, outRanges = array<i64: 0, 1>, target = #node0}> ({
    scf.for %i = %c0 to %c4 step %c1 {
      memref.store %one, %s0[%c0, %i] : memref<1x4xf32, strided<[8, 1]>>
    }
    "dhir.yield"() : () -> ()
  }) {name = "0", needBroadcast = true, partitioned = true, repId = 1 : i64} : (memref<1x4xf32, strided<[8, 1]>>, memref<4x8xf32>) -> !dhir.taskref
  %s1 = memref.subview %o[1, 0] [1, 4] [1, 1] : memref<4x8xf32> to memref<1x4xf32, strided<[8, 1], offset: 8>>
  %t1 = "dhir.task"(%s1, %o) <{inpRanges = array<i64>, operandSegmentSizes = array<i32: 0, 1, 1>, outRanges = array<i64: 1, 2>, target = #node1}> ({
    scf.for %i = %c0 to %c4 step %c1 {
      memref.store %two, %s1[%c0, %i] : memref<1x4xf32, strided<[8, 1], offset: 8>>
    }
    "dhir.yield"() : () -> ()
  }) {name = "1", needBroadcast = true, partitioned = true, repId = 1 : i64} : (memref<1x4xf32, strided<[8, 1], offset: 8>>, memref<4x8xf32>) -> !dhir.taskref
  return
}
