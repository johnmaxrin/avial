// REQUIRES: tier0
// DHIR-CATEGORY: depgraph-regression
// RUN: %dhir_opt %s %config_4_cpu --std-to-dhir --linalg-to-dhir --dhir-to-mpi | FileCheck %s --implicit-check-not=dhir.task

// CHECK-LABEL: func.func @nested_task_in_if
// CHECK: scf.if %arg0
// CHECK: scf.if
// CHECK: memref.store
// CHECK: dhir.local_cpu_region
// CHECK: mpi.barrier

func.func @nested_task_in_if(%cond: i1, %a: memref<8xf32>, %b: memref<8xf32>) {
  scf.if %cond {
    linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%b : memref<8xf32>)
  }
  return
}
