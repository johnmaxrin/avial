// REQUIRES: tier0
// DHIR-CATEGORY: memory
// A function's top-level memref.alloca ops go into its dhir.schedule, which
// is their AutomaticAllocationScope, and dhir-to-mpi clones each of them once,
// through the schedule's value mapping (so a dynamic size refers to the cloned
// memref.dim), at the top of the function, before any rank's scf.if. When the
// lowering fails, it leaves the schedule as it was: no use of an erased op.
// RUN: split-file %s %t
// RUN: %dhir_opt %t/dynamic.mlir --dhir-attach-topology=config=%configs/system_config_1_cpu.json --dhir-pipeline="std-to-dhir dhir-to-mpi" | FileCheck %s --check-prefix=DYN
// RUN: %dhir_opt %t/two_ranks.mlir --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s --check-prefix=RANKS
// RUN: not %dhir_opt %t/rollback.mlir --convert-std-to-dhir --convert-dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=ROLLBACK --implicit-check-not="NULL VALUE" --implicit-check-not="UNKNOWN SSA VALUE"

//--- dynamic.mlir
// DYN-LABEL: func.func @f(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<1024xf32>)
// DYN:     %[[DIM:.*]] = memref.dim %arg0, %{{.*}} : memref<?xf32>
// DYN:     %[[T:.*]] = memref.alloca(%[[DIM]]) : memref<?xf32>
// DYN:     %[[S:.*]] = memref.alloca() : memref<1024xf32>
// DYN-NOT: memref.alloca(
// DYN-NOT: memref.alloca() : memref<1024xf32>
// %arg1 may overlap %arg2. The last copy must see the preceding write.
// DYN:     memref.copy %arg0, %[[T]]
// DYN:     memref.copy %[[T]], %arg1
// DYN:     memref.copy %arg2, %[[S]]
// The empty task makes std-to-dhir turn @f into a schedule.
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @f(%a: memref<?xf32>, %b: memref<?xf32>, %c: memref<1024xf32>) {
  %task = "dhir.task"() <{operandSegmentSizes = array<i32: 0, 0, 0, 0>, outRanges = array<i64: 0, 0>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) : () -> !dhir.taskref
  %c0 = arith.constant 0 : index
  %d = memref.dim %a, %c0 : memref<?xf32>
  %t = memref.alloca(%d) : memref<?xf32>
  %s = memref.alloca() : memref<1024xf32>
  memref.copy %a, %t : memref<?xf32> to memref<?xf32>
  memref.copy %t, %b : memref<?xf32> to memref<?xf32>
  memref.copy %c, %s : memref<1024xf32> to memref<1024xf32>
  return
}

//--- two_ranks.mlir
// Tasks on two nodes write halves of one stack buffer: it is allocated once,
// before both ranks' scf.if.
// RANKS-LABEL: func.func @f(
// RANKS:     %[[T:.*]] = memref.alloca() : memref<4xf32>
// RANKS-NOT: memref.alloca() : memref<4xf32>
// RANKS:     scf.if
// RANKS:       memref.store %{{.*}}, %[[T]][%{{.*}}] : memref<4xf32>
// RANKS:     scf.if
// RANKS:       memref.store %{{.*}}, %[[T]][%{{.*}}] : memref<4xf32>
// RANKS:     memref.copy %[[T]], %arg0
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
#node1 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node1", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0, #node1]} {
  func.func @f(%o: memref<4xf32>) {
    %t = memref.alloca() : memref<4xf32>
    %one = arith.constant 1.0 : f32
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %t0 = "dhir.task"(%t) <{operandSegmentSizes = array<i32: 0, 1, 0, 0>, outRanges = array<i64: 0, 2>, target = #node0}> ({
      memref.store %one, %t[%c0] : memref<4xf32>
      "dhir.yield"() : () -> ()
    }) {name = "0", partitioned = true, repId = 1 : i64} : (memref<4xf32>) -> !dhir.taskref
    %t1 = "dhir.task"(%t) <{operandSegmentSizes = array<i32: 0, 1, 0, 0>, outRanges = array<i64: 2, 4>, target = #node1}> ({
      memref.store %one, %t[%c2] : memref<4xf32>
      "dhir.yield"() : () -> ()
    }) {name = "1", partitioned = true, repId = 1 : i64} : (memref<4xf32>) -> !dhir.taskref
    memref.copy %t, %o : memref<4xf32> to memref<4xf32>
    return
  }
}

//--- rollback.mlir
// The task's target is not one of the cluster's devices, so the lowering
// fails after it has started building the function; the schedule it leaves
// behind still uses its own alloca.
// ROLLBACK: error: task target device not found in dhir.target_devices
// ROLLBACK: error: failed to legalize operation 'dhir.schedule'
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
#node1 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node1", "gpu_count" = 0 : i32>
#other = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "other", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0, #node1]} {
  func.func @f(%o: memref<4xf32>) {
    %t = memref.alloca() : memref<4xf32>
    %one = arith.constant 1.0 : f32
    %c0 = arith.constant 0 : index
    %task = "dhir.task"(%t) <{operandSegmentSizes = array<i32: 0, 1, 0, 0>, outRanges = array<i64: 0, 4>, target = #other}> ({
      memref.store %one, %t[%c0] : memref<4xf32>
      "dhir.yield"() : () -> ()
    }) {name = "x", partitioned = true, repId = 1 : i64} : (memref<4xf32>) -> !dhir.taskref
    memref.copy %t, %o : memref<4xf32> to memref<4xf32>
    return
  }
}
