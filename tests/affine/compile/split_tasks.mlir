// REQUIRES: tier0
// DHIR-CATEGORY: a node's share of a loop
// The tasks lower-replicate makes of a split loop: their loops keep the indices of the whole loop, and a task names the
// rows of a buffer if it uses no others, or else the whole buffer. What they name is what a GPU node copies.
// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 | FileCheck %s
// RUN: %dhir_opt %s %config_4_costs --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 | FileCheck %s --check-prefix=COSTS
// RUN: %dhir_opt %s %config_2_gpu --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --dhir-to-mpi --mpi-impl=openmpi | FileCheck %s --check-prefix=GPU

// 5 iterations: 0 and 2, 4, 6, 8. The rows of a node end where those of the next one start, and the last ones just after
// the last iteration.
// CHECK-LABEL: scheduleName = "steps"
// CHECK: "dhir.task"{{.*}}outRanges = array<i64: 0, 4>
// CHECK: "dhir.task"{{.*}}outRanges = array<i64: 4, 6>
// CHECK: "dhir.task"{{.*}}outRanges = array<i64: 6, 8>
// CHECK: "dhir.task"{{.*}}outRanges = array<i64: 8, 9>

// With costs 0.25, 0.9, 1.5 and 0.55.
// COSTS-LABEL: scheduleName = "steps"
// COSTS: "dhir.task"{{.*}}outRanges = array<i64: 0, 6>
// COSTS: "dhir.task"{{.*}}outRanges = array<i64: 6, 8>
// COSTS: "dhir.task"{{.*}}outRanges = array<i64: 8, 9>
// COSTS-NOT: "dhir.task"
// COSTS-LABEL: scheduleName = "neighbours"

// GPU-LABEL: func.func @steps
func.func @steps(%b: memref<10xf32>) {
  %one = arith.constant 1.0 : f32
  affine.for %i = 0 to 10 step 2 {
    affine.store %one, %b[%i] : memref<10xf32>
  }
  return
}

// The body reads two rows of %a that belong to other nodes.
// CHECK-LABEL: scheduleName = "neighbours"
// CHECK: %[[B0:.*]] = memref.subview %arg1[1, 0] [3, 4] [1, 1]
// CHECK: "dhir.task"(%arg0, %[[B0]], %arg1)
// CHECK: %[[B1:.*]] = memref.subview %arg1[4, 0] [3, 4] [1, 1]
// CHECK: "dhir.task"(%arg0, %[[B1]], %arg1)
// CHECK-DAG: %[[LB:.*]] = arith.constant 4 : index
// CHECK-DAG: %[[UB:.*]] = arith.constant 7 : index
// CHECK: scf.parallel (%[[I:.*]]) = (%[[LB]]) to (%[[UB]])
// CHECK: %[[ROW:.*]] = arith.subi %[[I]], %[[LB]]
// CHECK: %[[ABOVE:.*]] = arith.addi %[[I]], %
// CHECK: memref.load %arg0[%[[ABOVE]], %
// CHECK: memref.store %{{.*}}, %[[B1]][%[[ROW]], %

// A GPU task uses all of %a, and its own rows of %b.
// GPU-LABEL: func.func @neighbours
// GPU: memref.reinterpret_cast {{.*}} to memref<6x4xf32>
// GPU: memref.reinterpret_cast {{.*}} to memref<14x4xf32>
// GPU: memref.reinterpret_cast {{.*}} to memref<6x4xf32>
// GPU: memref.reinterpret_cast {{.*}} to memref<14x4xf32>
// GPU-NOT: memref.reinterpret_cast
func.func @neighbours(%a: memref<14x4xf32>, %b: memref<14x4xf32>) {
  affine.for %i = 1 to 13 {
    affine.for %j = 0 to 4 {
      %x = affine.load %a[%i - 1, %j] : memref<14x4xf32>
      %y = affine.load %a[%i + 1, %j] : memref<14x4xf32>
      %z = arith.addf %x, %y : f32
      affine.store %z, %b[%i, %j] : memref<14x4xf32>
    }
  }
  return
}

// The condition keeps the body off the rows %a does not have, so a slice of the last node's rows would leave %a.
// CHECK-LABEL: scheduleName = "guarded_read"
// CHECK-NOT: memref.subview %arg0
// CHECK-COUNT-4: "dhir.task"(%arg0, %
// CHECK-NOT: memref.subview %arg0

// GPU-LABEL: func.func @guarded_read
func.func @guarded_read(%a: memref<6xf32>, %b: memref<8xf32>) {
  %zero = arith.constant 0.0 : f32
  affine.for %i = 0 to 8 {
    %v = affine.if affine_set<(d0) : (5 - d0 >= 0)>(%i) -> f32 {
      %x = affine.load %a[%i] : memref<6xf32>
      affine.yield %x : f32
    } else {
      affine.yield %zero : f32
    }
    affine.store %v, %b[%i] : memref<8xf32>
  }
  return
}
