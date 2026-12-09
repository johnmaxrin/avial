// REQUIRES: tier0
// DHIR-CATEGORY: depgraph-regression
// The pure-init linalg.fill after the task loop lowers to a non-task scf.for; that must error, not be dropped.
// RUN: not %dhir_opt %s %config_4_cpu --std-to-dhir --linalg-to-dhir --dhir-to-mpi 2>&1 | FileCheck %s

// CHECK: error: 'scf.for' op non-task loop inside a looped schedule is not supported
func.func @nontask_loop_with_task_loop(%a: memref<8xf32>, %b: memref<8xf32>) {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : f32
  scf.for %i = %c0 to %c2 step %c1 {
    linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%b : memref<8xf32>)
  }
  linalg.fill ins(%zero : f32) outs(%b : memref<8xf32>)
  return
}
