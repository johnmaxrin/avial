// REQUIRES: tier0
// DHIR-CATEGORY: depgraph-regression
// Tasks nested below the task loop body get a located error, not a legalization failure.
// RUN: not %dhir_opt %s %config_4_cpu --std-to-dhir --linalg-to-dhir --dhir-to-mpi 2>&1 | FileCheck %s

// CHECK: error: 'scf.for' op nested dhir.task inside the task loop body is not supported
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
