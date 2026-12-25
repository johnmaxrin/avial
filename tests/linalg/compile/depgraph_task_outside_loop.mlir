// REQUIRES: tier0
// DHIR-CATEGORY: depgraph-regression
// Tasks after the task loop: they run once, after the loop, and not in each of its iterations. They read all of %t, so
// every node must have received it before.
// RUN: %dhir_opt %s %config_4_cpu --std-to-dhir --linalg-to-dhir --distribute-min-work=0 --dhir-to-mpi | FileCheck %s

// The first task's rows of %t have 5 products each, the second's of %y have 8.
// CHECK-LABEL: func.func @task_after_loop
// CHECK: {{^    }}scf.for %{{.*}} = %c0 to %c3 step %c1 {
// CHECK-NOT: to %c8 step
// CHECK: to %c5 step
// CHECK-NOT: to %c8 step
// CHECK: func.call @dhir_comm_allgather
// CHECK-NEXT: {{^    }}}
// CHECK-NOT: to %c5 step
// CHECK-COUNT-4: to %c8 step
// CHECK-NOT: to %c5 step
// CHECK: call @dhir_comm_gather
// CHECK-NOT: call @dhir_comm_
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
