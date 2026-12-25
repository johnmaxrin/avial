// REQUIRES: tier0
// DHIR-CATEGORY: lower-replicate
// A replicated loop whose bounds are arguments: the nodes' rows are computed in front of the tasks, each task runs its
// part of the loop on slices of the buffers, and the slices are limited to the rows the buffer has.
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --affine-to-dhir --std-to-dhir --lower-replicate | %dhir_opt -canonicalize -cse | FileCheck %s
// RUN: %dhir_opt %s %config_4_costs --affine-to-dhir --std-to-dhir --lower-replicate | %dhir_opt -canonicalize -cse | FileCheck %s --check-prefix=COSTS

// Half of the iterations, rounded, go to node 0; a loop that ends before it starts has none.
// CHECK: ^bb0(%[[A:.*]]: memref<?x4xf32>, %[[B:.*]]: memref<?x4xf32>, %[[M:.*]]: index, %[[N:.*]]: index):
// CHECK: %[[RANGE:.*]] = arith.subi %[[N]], %[[M]]
// CHECK: %[[LENGTH:.*]] = arith.maxsi %[[RANGE]], %c0
// CHECK: %[[COUNT:.*]] = arith.ceildivui %[[LENGTH]], %c2
// CHECK: %[[PLUS:.*]] = arith.addi %[[COUNT]], %c1
// CHECK: %[[HALF:.*]] = arith.divui %[[PLUS]], %c2
// CHECK: %[[ROWS:.*]] = arith.muli %[[HALF]], %c2
// CHECK: %[[MIDDLE:.*]] = arith.addi %[[M]], %[[ROWS]]
// CHECK: %[[ALL:.*]] = arith.muli %[[COUNT]], %c2
// CHECK: %[[END:.*]] = arith.addi %[[M]], %[[ALL]]
// CHECK: %[[DIM:.*]] = memref.dim %[[A]], %c0
// CHECK: %[[LOW:.*]] = arith.maxsi %[[M]], %c0
// CHECK: %[[FIRST:.*]] = arith.minsi %[[LOW]], %[[DIM]]
// CHECK: %[[SLICE:.*]] = memref.subview %[[A]][%[[FIRST]], 0]
// CHECK: "dhir.task"(%[[SLICE]],
// CHECK-SAME: partitioned = false
// CHECK: scf.parallel (%[[I:.*]]) = (%[[M]]) to (%[[MIDDLE]]) step (%c2)
// CHECK: %[[ROW:.*]] = arith.subi %[[I]], %[[FIRST]]
// CHECK: memref.load %[[SLICE]][%[[ROW]], %c0]
// CHECK: "dhir.task"(
// CHECK: scf.parallel (%{{.*}}) = (%[[MIDDLE]]) to (%[[END]]) step (%c2)
// CHECK-NOT: "dhir.task"(

// The costs 0.25, 0.9, 1.5 and 0.55 give the first node 0.527 of the iterations, or 552176 / 2^20 of them.
// COSTS: arith.muli %{{.*}}, %c552176
// COSTS: arith.addi %{{.*}}, %c524288
// COSTS: arith.divui %{{.*}}, %c1048576
// COSTS: arith.muli %{{.*}}, %c705558
// COSTS: arith.muli %{{.*}}, %c797587
// COSTS-COUNT-4: "dhir.task"(
// COSTS-NOT: "dhir.task"(
func.func @f(%a: memref<?x4xf32>, %b: memref<?x4xf32>, %m: index, %n: index) {
  affine.for %i = %m to %n step 2 {
    %x = affine.load %a[%i, 0] : memref<?x4xf32>
    affine.store %x, %b[%i, 1] : memref<?x4xf32>
  }
  return
}
