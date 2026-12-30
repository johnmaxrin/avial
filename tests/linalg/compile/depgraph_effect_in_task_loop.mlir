// REQUIRES: tier0
// DHIR-CATEGORY: depgraph-regression
// RUN: %dhir_opt %s %config_4_cpu --std-to-dhir --linalg-to-dhir --dhir-to-mpi | FileCheck %s --implicit-check-not=dhir.task

// CHECK-LABEL: func.func @fill_between_tasks
// CHECK: scf.for {{.*}} to %c3
// CHECK: arith.mulf
// CHECK: dhir.local_cpu_region
// CHECK: memref.store %cst, %arg2
// CHECK: arith.addf
// CHECK: dhir.local_cpu_region
// CHECK: mpi.barrier

func.func @fill_between_tasks(%a: memref<8x8xf32>, %b: memref<8x8xf32>, %c: memref<8x8xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %z = arith.constant 0.0 : f32
  scf.for %i = %c0 to %c3 step %c1 {
    linalg.matmul ins(%a, %b : memref<8x8xf32>, memref<8x8xf32>) outs(%c : memref<8x8xf32>)
    linalg.fill ins(%z : f32) outs(%c : memref<8x8xf32>)
    linalg.add ins(%a, %b : memref<8x8xf32>, memref<8x8xf32>) outs(%c : memref<8x8xf32>)
  }
  return
}
