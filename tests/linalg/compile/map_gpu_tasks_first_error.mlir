// REQUIRES: tier0
// DHIR-CATEGORY: gpu-kernels
// dhir-map-gpu-tasks stops at the first GPU task it cannot map. Before, the
// failure only returned from the walk's callback, so the pass went on mapping
// the remaining tasks and reported their errors too.
// RUN: not %dhir_opt %s --dhir-map-gpu-tasks 2>&1 | FileCheck %s --implicit-check-not=error:

// CHECK: error: the outermost parallel loop of a GPU task has 1 reduction(s), which dhir-map-gpu-tasks cannot tile
#gpu_node = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 1 : i32, "gpu_arch" = ["sm_61"], "gpu_id" = [0 : i32]>
func.func @two(%m: memref<16xf32>, %f: f32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %t0 = "dhir.task"(%m) <{inpRanges = array<i64>, operandSegmentSizes = array<i32: 0, 1, 0>, outRanges = array<i64: 0, 16>, target = #gpu_node}> ({
  ^bb0(%a: memref<16xf32>):
    %s = scf.parallel (%i) = (%c0) to (%c16) step (%c1) init (%f) -> f32 {
      scf.reduce(%f : f32) {
      ^bb0(%x: f32, %y: f32):
        %z = arith.addf %x, %y : f32
        scf.reduce.return %z : f32
      }
    }
    "dhir.yield"() : () -> ()
  }) {name = "0", repId = 1 : i64} : (memref<16xf32>) -> !dhir.taskref
  %t1 = "dhir.task"(%m) <{inpRanges = array<i64>, operandSegmentSizes = array<i32: 0, 1, 0>, outRanges = array<i64: 0, 16>, target = #gpu_node}> ({
  ^bb0(%a: memref<16xf32>):
    %s = scf.parallel (%i) = (%c0) to (%c16) step (%c1) init (%f) -> f32 {
      scf.reduce(%f : f32) {
      ^bb0(%x: f32, %y: f32):
        %z = arith.addf %x, %y : f32
        scf.reduce.return %z : f32
      }
    }
    "dhir.yield"() : () -> ()
  }) {name = "1", repId = 2 : i64} : (memref<16xf32>) -> !dhir.taskref
  return
}
