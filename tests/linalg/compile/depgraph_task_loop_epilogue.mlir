// REQUIRES: tier0
// DHIR-CATEGORY: depgraph-regression
// In a looped schedule, ops with memory effects after the last task of the
// loop body run at the end of each iteration, after the last level's
// communication, and those after the task loop run after it: a fill after the
// task, and the deallocs dhir-bufferize adds for a buffer allocated in or
// before the loop.
// RUN: %dhir_opt %s %config_4_cpu --std-to-dhir --linalg-to-dhir --distribute-min-work=0 --dhir-to-mpi --skip-mpi-init | FileCheck %s --check-prefix=FILL
// RUN: %dhir_opt %s --dhir-bufferize | %dhir_opt - %config_4_cpu --std-to-dhir --linalg-to-dhir --distribute-min-work=0 --dhir-to-mpi --skip-mpi-init | FileCheck %s

// The fill runs in the loop, after the last node's task (whose output it
// overwrites, so there is nothing to send): its two loops close, then the task
// loop, then the distributed arm ends.
// FILL-LABEL: func.func @fill_after_task(
// FILL:         scf.for
// The old accumulator can be read on a peer before the epilogue fill.
// FILL:           memref.copy %arg2,
// FILL:           call @dhir_comm_bcast(
// FILL-COUNT-4:   scf.if
// FILL-NOT:       {{scf.if|call @dhir_comm}}
// FILL:           memref.store %cst, %arg2
// FILL-NEXT:    }
// FILL-NEXT:    }
// FILL-NEXT:    }
// FILL-NEXT:    } else {
// FILL-NOT:     call @dhir_comm
// FILL:         memref.store %cst, %arg2
// FILL:         mpi.barrier
// FILL-NEXT:    return

// The dealloc is the last op of the loop body, or comes after the loop, right
// before leaving the distributed arm. Each ordered path has its own free.
// CHECK-LABEL: func.func @alloc_in_loop(
// CHECK:         scf.for
// CHECK-NEXT:      %[[T:.*]] = memref.alloc()
// CHECK-COUNT-8:   scf.if
// CHECK:           call @dhir_comm_gather(
// CHECK:           memref.dealloc %[[T]]
// CHECK-NEXT:    }
// CHECK-NEXT:    } else {
// CHECK-NOT:     call @dhir_comm
// CHECK:         memref.dealloc
// CHECK:         mpi.barrier
// CHECK-NEXT:    return

// CHECK-LABEL: func.func @alloc_before_loop(
// CHECK:         %[[T2:.*]] = memref.alloc()
// CHECK-NEXT:    scf.for
// CHECK-NOT:     memref.dealloc %[[T2]] :
// CHECK:         memref.dealloc %[[T2]] :
// CHECK-NEXT:    } else {
// CHECK-NOT:     call @dhir_comm
// CHECK:         memref.dealloc
// CHECK:         mpi.barrier
// CHECK-NEXT:    return

func.func @fill_after_task(%a: memref<8x8xf32> {dhir.replicated}, %b: memref<8x8xf32> {dhir.replicated}, %c: memref<8x8xf32> {dhir.replicated}) {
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

func.func @alloc_in_loop(%a: memref<16x16xf32> {dhir.replicated}, %b: memref<16x16xf32> {dhir.replicated}) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  scf.for %i = %c0 to %c3 step %c1 {
    %t = memref.alloc() : memref<16x16xf32>
    linalg.mul ins(%a, %b : memref<16x16xf32>, memref<16x16xf32>) outs(%t : memref<16x16xf32>)
    linalg.add ins(%t, %b : memref<16x16xf32>, memref<16x16xf32>) outs(%a : memref<16x16xf32>)
  }
  return
}

func.func @alloc_before_loop(%a: memref<16x16xf32> {dhir.replicated}, %b: memref<16x16xf32> {dhir.replicated}) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %t = memref.alloc() : memref<16x16xf32>
  scf.for %i = %c0 to %c3 step %c1 {
    linalg.mul ins(%a, %b : memref<16x16xf32>, memref<16x16xf32>) outs(%t : memref<16x16xf32>)
    linalg.add ins(%t, %b : memref<16x16xf32>, memref<16x16xf32>) outs(%a : memref<16x16xf32>)
  }
  return
}
