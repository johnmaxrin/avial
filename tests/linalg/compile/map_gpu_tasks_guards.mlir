// REQUIRES: tier0
// DHIR-CATEGORY: gpu-kernels
// dhir-map-gpu-tasks on loop nests that scf::tileParallelLoop cannot tile as
// they are: a step other than 1 is normalized first (the tiler's in-bounds
// check is only right for unit steps), a nest that is already mapped is left
// alone, and a loop with reductions is an error rather than a crash.

// RUN: %dhir_opt %s --split-input-file --dhir-map-gpu-tasks --verify-diagnostics | FileCheck %s

#gpu_node = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 1 : i32, "gpu_arch" = ["sm_61"], "gpu_id" = [0 : i32]>

// i = 0, 3, 6, 9, 12: five iterations in one tile of 8. Unnormalized, the
// in-bounds check would compare 3 * i with 13 and drop i = 6, 9 and 12.
// CHECK: #[[$TIMES3:.*]] = affine_map<(d0) -> (d0 * 3)>
// CHECK-LABEL: func.func @strided(
// CHECK: scf.parallel (%{{.*}}) = (%c0{{.*}}) to (%c5{{.*}}) step (%c8{{.*}})
// CHECK: scf.parallel (%{{.*}}) = (%c0{{.*}}) to (%c8{{.*}}) step (%c1{{(_[0-9]+)?}})
// CHECK: %[[I:.*]] = affine.apply #[[$TIMES3]](
// CHECK: memref.store %{{.*}}, %{{.*}}[%[[I]]]
func.func @strided(%m: memref<13xf32>, %f: f32) {
  %c0 = arith.constant 0 : index
  %c3 = arith.constant 3 : index
  %c13 = arith.constant 13 : index
  %t = "dhir.task"(%m) <{inpRanges = array<i64>, operandSegmentSizes = array<i32: 0, 1, 0>, outRanges = array<i64: 0, 13>, target = #gpu_node}> ({
  ^bb0(%a: memref<13xf32>):
    scf.parallel (%i) = (%c0) to (%c13) step (%c3) {
      memref.store %f, %a[%i] : memref<13xf32>
      scf.reduce
    }
    "dhir.yield"() : () -> ()
  }) : (memref<13xf32>) -> !dhir.taskref
  return
}

// -----

#gpu_node = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 1 : i32, "gpu_arch" = ["sm_61"], "gpu_id" = [0 : i32]>

// CHECK-LABEL: func.func @mapped(
// CHECK: scf.parallel
// CHECK-NOT: scf.parallel
// CHECK: mapping = [#gpu.loop_dim_map<processor = thread_x,
func.func @mapped(%m: memref<4xf32>, %f: f32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %t = "dhir.task"(%m) <{inpRanges = array<i64>, operandSegmentSizes = array<i32: 0, 1, 0>, outRanges = array<i64: 0, 4>, target = #gpu_node}> ({
  ^bb0(%a: memref<4xf32>):
    scf.parallel (%i) = (%c0) to (%c4) step (%c1) {
      memref.store %f, %a[%i] : memref<4xf32>
      scf.reduce
    } {mapping = [#gpu.loop_dim_map<processor = thread_x, map = (d0) -> (d0), bound = (d0) -> (d0)>]}
    "dhir.yield"() : () -> ()
  }) : (memref<4xf32>) -> !dhir.taskref
  return
}

// -----

#gpu_node = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 1 : i32, "gpu_arch" = ["sm_61"], "gpu_id" = [0 : i32]>

func.func @reduction(%m: memref<4xf32>, %out: memref<f32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %zero = arith.constant 0.0 : f32
  %t = "dhir.task"(%m, %out) <{inpRanges = array<i64: 0, 4>, operandSegmentSizes = array<i32: 1, 1, 0>, outRanges = array<i64: 0, 0>, target = #gpu_node}> ({
  ^bb0(%a: memref<4xf32>, %o: memref<f32>):
    // expected-error @below {{the outermost parallel loop of a GPU task has 1 reduction(s), which dhir-map-gpu-tasks cannot tile}}
    %sum = scf.parallel (%i) = (%c0) to (%c4) step (%c1) init (%zero) -> f32 {
      %v = memref.load %a[%i] : memref<4xf32>
      scf.reduce(%v : f32) {
      ^bb0(%x: f32, %y: f32):
        %s = arith.addf %x, %y : f32
        scf.reduce.return %s : f32
      }
    }
    memref.store %sum, %o[] : memref<f32>
    "dhir.yield"() : () -> ()
  }) : (memref<4xf32>, memref<f32>) -> !dhir.taskref
  return
}
