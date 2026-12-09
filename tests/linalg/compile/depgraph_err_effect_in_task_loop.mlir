// REQUIRES: tier0
// DHIR-CATEGORY: depgraph-regression
// Non-task ops in the task loop are cloned ahead of the tasks, so a fill after a task must error.
// RUN: not %dhir_opt %s %config_4_cpu --std-to-dhir --linalg-to-dhir --dhir-to-mpi 2>&1 | FileCheck %s

// CHECK: error: 'scf.for' op has memory effects after a dhir.task in the task loop; hoisting would reorder it
func.func @fill_after_task(%a: memref<8x8xf32>, %b: memref<8x8xf32>, %c: memref<8x8xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %z = arith.constant 0.0 : f32
  scf.for %i = %c0 to %c3 step %c1 {
    linalg.matmul ins(%a, %b : memref<8x8xf32>, memref<8x8xf32>) outs(%c : memref<8x8xf32>)
    linalg.fill ins(%z : f32) outs(%c : memref<8x8xf32>)
  }
  return
}
