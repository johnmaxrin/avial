// REQUIRES: tier0
// DHIR-CATEGORY: depgraph-regression
// The pure-init linalg.fill after the task loop lowers to a scf.for that is not a task: every node must run it, after
// the task loop, or the loop's results would replace the zeros.
// RUN: %dhir_opt %s %config_4_cpu --std-to-dhir --linalg-to-dhir --distribute-min-work=0 --dhir-to-mpi | FileCheck %s

// CHECK-LABEL: func.func @nontask_loop_with_task_loop
// CHECK-NOT: memref.store %cst, %arg1
// CHECK: memref.copy %arg0, %[[SNAP:.*]] :
// CHECK: call @dhir_comm_bcast
// CHECK: scf.for
// CHECK-NOT: call @dhir_comm_bcast
// CHECK: func.call @dhir_comm_gather
// CHECK-NEXT: }
// CHECK-NEXT: memref.dealloc %[[SNAP]]
// CHECK-NEXT: scf.for %[[I:.*]] = %c0 to %c8 step %c1 {
// CHECK-NEXT: memref.store %cst, %arg1[%[[I]]] : memref<8xf32>
// CHECK-NEXT: }
// CHECK-NEXT: } else {
// CHECK-NOT: call @dhir_comm
// CHECK: memref.store %cst, %arg1
// CHECK-NOT: scf.for
// CHECK: mpi.barrier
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
