// REQUIRES: tier0
// DHIR-CATEGORY: depgraph-regression
// A memory op using another memory op's result must be scheduled after it (SSA def-use edge).
// RUN: %dhir_opt %s %config_4_cpu --std-to-dhir --linalg-to-dhir --dhir-to-mpi --skip-mpi-init | FileCheck %s
// RUN: %dhir_opt %s %config_4_cpu --std-to-dhir --linalg-to-dhir --dhir-to-mpi --debug-depgraph -o /dev/null 2>&1 | FileCheck %s --check-prefix=LEVELS

// The add's 4 tasks, then the load, then the store.
// LEVELS: Dependency (SSA def-use): Task 4 {{.*}} -> Task 5 {{.*}}
// LEVELS: Level 0: 4 tasks
// LEVELS: Level 1: 1 tasks
// LEVELS: Level 2: 1 tasks

// CHECK-LABEL: func.func @memop_ssa_use
// CHECK: %[[V:.*]] = memref.load %arg1[%{{.*}}] : memref<8xf32>
// CHECK: memref.store %[[V]], %arg2
func.func @memop_ssa_use(%a: memref<8xf32>, %b: memref<8xf32>, %out: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%b : memref<8xf32>)
  %v = memref.load %b[%c0] : memref<8xf32>
  memref.store %v, %out[%c0] : memref<1xf32>
  return
}
