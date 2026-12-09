// REQUIRES: tier0
// DHIR-CATEGORY: depgraph-regression
// Post-task memref.load feeding a prologue-hoisted pure op must fail instead of reordering before tasks.
// RUN: not %dhir_opt %s %config_4_cpu --std-to-dhir --linalg-to-dhir --dhir-to-mpi 2>&1 | FileCheck %s

// CHECK: error: 'memref.load' op has results used by prologue-hoisted op; hoisting would reorder it before tasks
func.func @post_task_load_escape(%a: memref<8xf32>, %b: memref<8xf32>, %out: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1.0 : f32
  linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%b : memref<8xf32>)
  %v = memref.load %b[%c0] : memref<8xf32>
  %u = arith.addf %v, %c1 : f32
  memref.store %u, %out[%c0] : memref<1xf32>
  return
}
