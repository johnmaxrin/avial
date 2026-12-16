// REQUIRES: tier0
// DHIR-CATEGORY: depgraph-regression
// A pure op that uses a scheduled memory op's result is scheduled after it,
// not hoisted into the prologue ahead of its operand.
// RUN: %dhir_opt %s %config_4_cpu --std-to-dhir --linalg-to-dhir --dhir-to-mpi --skip-mpi-init | FileCheck %s

// CHECK-LABEL: func.func @post_task_load(
// CHECK-NOT:   arith.addf %{{.*}}, %cst
// CHECK:       %[[V:.*]] = memref.load %arg1[%c0] : memref<8xf32>
// CHECK:       %[[U:.*]] = arith.addf %[[V]], %cst : f32
// CHECK:       memref.store %[[U]], %arg2[%c0] : memref<1xf32>
func.func @post_task_load(%a: memref<8xf32>, %b: memref<8xf32>, %out: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1.0 : f32
  linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%b : memref<8xf32>)
  %v = memref.load %b[%c0] : memref<8xf32>
  %u = arith.addf %v, %c1 : f32
  memref.store %u, %out[%c0] : memref<1xf32>
  return
}
