// REQUIRES: tier0
// DHIR-CATEGORY: depgraph-regression
// A dhir.task nested in an op other than an scf.for (here scf.if) must emit a diagnostic error.
// RUN: not %dhir_opt %s %config_4_cpu --std-to-dhir --linalg-to-dhir --dhir-to-mpi 2>&1 | FileCheck %s

// CHECK: error: 'scf.if' op has a dhir.task nested in it, which is supported only in an scf.for
func.func @nested_task_in_if(%cond: i1, %a: memref<8xf32>, %b: memref<8xf32>) {
  scf.if %cond {
    linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%b : memref<8xf32>)
  }
  return
}
