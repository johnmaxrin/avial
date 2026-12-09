// REQUIRES: tier0
// DHIR-CATEGORY: depgraph-regression
// A task after the task loop would be emitted inside the cloned loop and rerun every iteration.
// RUN: not %dhir_opt %s %config_4_cpu --std-to-dhir --linalg-to-dhir --dhir-to-mpi 2>&1 | FileCheck %s

// CHECK: error: 'dhir.task' op outside the task loop is not supported in a looped schedule
func.func @task_after_loop(%a: memref<8x5xf32>, %b: memref<5x4xf32>, %t: memref<8x4xf32>,
                           %x: memref<8x8xf32>, %y: memref<8x4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  scf.for %i = %c0 to %c3 step %c1 {
    linalg.matmul ins(%a, %b : memref<8x5xf32>, memref<5x4xf32>) outs(%t : memref<8x4xf32>)
  }
  linalg.matmul ins(%x, %t : memref<8x8xf32>, memref<8x4xf32>) outs(%y : memref<8x4xf32>)
  return
}
