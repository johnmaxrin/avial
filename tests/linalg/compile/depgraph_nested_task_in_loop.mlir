// REQUIRES: tier0
// DHIR-CATEGORY: depgraph-regression
// RUN: %dhir_opt %s %config_4_cpu --std-to-dhir --linalg-to-dhir --dhir-to-mpi | FileCheck %s --implicit-check-not=dhir.task

// CHECK-LABEL: func.func @nested_task_loop
// CHECK: scf.for {{.*}} to %c3
// CHECK: scf.for {{.*}} to %c3
// CHECK: scf.if
// CHECK: arith.mulf
// CHECK: memref.store
// CHECK: dhir.local_cpu_region
// CHECK: mpi.barrier

func.func @nested_task_loop(%a: memref<8x5xf32>, %b: memref<5x4xf32>, %t: memref<8x4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  scf.for %i = %c0 to %c3 step %c1 {
    scf.for %j = %c0 to %c3 step %c1 {
      linalg.matmul ins(%a, %b : memref<8x5xf32>, memref<5x4xf32>) outs(%t : memref<8x4xf32>)
    }
  }
  return
}
