// REQUIRES: tier0
// DHIR-CATEGORY: memory
// dhir-to-mpi allocates each intermediate buffer just before the first level
// that uses it, on every rank, and after freeing the buffers whose last use
// came before. Before, it allocated all of them at the start of the function,
// so they all existed at once.
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s

// CHECK-LABEL: func.func @chain(
// CHECK:         call @buildRankNodeMaps
// CHECK:         mpi.allreduce
// CHECK:         scf.if
// CHECK-NOT:     scf.if
// CHECK:         %[[T1:.*]] = memref.alloc() : memref<64x64xf32>
// CHECK-NOT:     memref.alloc()
// The first add; each node reads only its own rows of it.
// CHECK-COUNT-2: scf.if
// CHECK-NOT:     {{scf.if|call @dhir_comm}}
// CHECK:         %[[T2:.*]] = memref.alloc() : memref<64x64xf32>
// CHECK-COUNT-2: scf.if
// CHECK-NOT:     call @dhir_comm
// CHECK:         memref.dealloc %[[T1]]
// CHECK-COUNT-2: scf.if
// CHECK:         memref.dealloc %[[T2]]
func.func @chain(%a: memref<64x64xf32> {dhir.replicated}, %out: memref<64x64xf32> {dhir.replicated}) {
  %t1 = memref.alloc() : memref<64x64xf32>
  linalg.add ins(%a, %a : memref<64x64xf32>, memref<64x64xf32>) outs(%t1 : memref<64x64xf32>)
  %t2 = memref.alloc() : memref<64x64xf32>
  linalg.add ins(%t1, %t1 : memref<64x64xf32>, memref<64x64xf32>) outs(%t2 : memref<64x64xf32>)
  memref.dealloc %t1 : memref<64x64xf32>
  linalg.add ins(%t2, %t2 : memref<64x64xf32>, memref<64x64xf32>) outs(%out : memref<64x64xf32>)
  memref.dealloc %t2 : memref<64x64xf32>
  return
}

// %t1 is freed in the level that is the first to use %t3: first the free, then
// the allocation. Each owner copies its slice into the newly allocated %t2.
// The view of %t3 is created only after freeing %t1.
// CHECK-LABEL: func.func @copy_and_view(
// CHECK:         %[[T1:.*]] = memref.alloc() : memref<6x4xf32>
// CHECK-NEXT:    %[[SRC0:.*]] = memref.subview %[[T1]][0, 0] [3, 4]
// CHECK-NEXT:    %[[SRC1:.*]] = memref.subview %[[T1]][3, 0] [3, 4]
// CHECK-NOT:     memref.alloc()
// CHECK-COUNT-2: scf.if
// CHECK-NOT:     {{memref.alloc|call @dhir_comm}}
// CHECK:         %[[T2:.*]] = memref.alloc() : memref<6x4xf32>
// CHECK-NOT:     {{memref.alloc|memref.dealloc|call @dhir_comm}}
// CHECK:         scf.if
// CHECK-NEXT:    %[[DST0:.*]] = memref.subview %[[T2]][0, 0] [3, 4]
// CHECK-NEXT:    memref.copy %[[SRC0]], %[[DST0]]
// CHECK-NEXT:    }
// CHECK-NOT:     {{memref.alloc|memref.dealloc|call @dhir_comm}}
// CHECK:         scf.if
// CHECK-NEXT:    %[[DST1:.*]] = memref.subview %[[T2]][3, 0] [3, 4]
// CHECK-NEXT:    memref.copy %[[SRC1]], %[[DST1]]
// CHECK-NEXT:    }
// CHECK-NEXT:    memref.dealloc %[[T1]]
// CHECK-NOT:     scf.if
// CHECK:         %[[T3:.*]] = memref.alloc() : memref<8x4xf32>
// CHECK-NEXT:    %[[ROWS:.*]] = memref.subview %[[T3]][2, 0] [6, 4]
// CHECK:         scf.if
// CHECK:         memref.dealloc %[[T2]]
// CHECK:         memref.dealloc %[[T3]]
func.func @copy_and_view(%a: memref<6x4xf32> {dhir.replicated}, %out: memref<6x4xf32> {dhir.replicated}) {
  %t1 = memref.alloc() : memref<6x4xf32>
  linalg.add ins(%a, %a : memref<6x4xf32>, memref<6x4xf32>) outs(%t1 : memref<6x4xf32>)
  %t2 = memref.alloc() : memref<6x4xf32>
  memref.copy %t1, %t2 : memref<6x4xf32> to memref<6x4xf32>
  memref.dealloc %t1 : memref<6x4xf32>
  %t3 = memref.alloc() : memref<8x4xf32>
  %rows = memref.subview %t3[2, 0] [6, 4] [1, 1] : memref<8x4xf32> to memref<6x4xf32, strided<[4, 1], offset: 8>>
  linalg.mul ins(%t2, %a : memref<6x4xf32>, memref<6x4xf32>) outs(%rows : memref<6x4xf32, strided<[4, 1], offset: 8>>)
  linalg.sub ins(%rows, %t2 : memref<6x4xf32, strided<[4, 1], offset: 8>>, memref<6x4xf32>) outs(%out : memref<6x4xf32>)
  memref.dealloc %t2 : memref<6x4xf32>
  memref.dealloc %t3 : memref<8x4xf32>
  return
}

// Both stack buffers precede the rank guards in the distributed arm.
// CHECK-LABEL: func.func @stack(
// CHECK:         memref.alloca() : memref<8xf32>
// CHECK:         memref.alloca() : memref<8xf32>
// CHECK:         scf.if
// CHECK-NOT:     memref.alloca()
// CHECK:         } else {
// CHECK-COUNT-2: memref.alloca() : memref<8xf32>
// CHECK:         return
func.func @stack(%a: memref<8xf32>, %out: memref<8xf32>) {
  %t1 = memref.alloca() : memref<8xf32>
  linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%t1 : memref<8xf32>)
  %t2 = memref.alloca() : memref<8xf32>
  linalg.add ins(%t1, %t1 : memref<8xf32>, memref<8xf32>) outs(%t2 : memref<8xf32>)
  linalg.add ins(%t2, %t2 : memref<8xf32>, memref<8xf32>) outs(%out : memref<8xf32>)
  return
}

// The intermediate outlives the task loop. A nonempty preheader seeds the
// loop-carried output. Its owners retain their updates until exit.
// CHECK-LABEL: func.func @loop(
// CHECK:         %[[T:.*]] = memref.alloc() : memref<8xf32>
// CHECK:         call @dhir_comm_bcast(
// CHECK:         scf.for
// CHECK-NOT:     call @dhir_comm
// CHECK-NOT:     memref.alloc()
// CHECK:         call @dhir_comm_gather(
// CHECK-NOT:     memref.alloc()
// CHECK:         memref.dealloc %[[T]]
func.func @loop(%a: memref<8xf32> {dhir.replicated}, %out: memref<8xf32> {dhir.replicated}) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %t = memref.alloc() : memref<8xf32>
  scf.for %i = %c0 to %c3 step %c1 {
    linalg.add ins(%a, %out : memref<8xf32>, memref<8xf32>) outs(%t : memref<8xf32>)
    linalg.add ins(%t, %t : memref<8xf32>, memref<8xf32>) outs(%out : memref<8xf32>)
  }
  memref.dealloc %t : memref<8xf32>
  return
}

// Also without a deallocation after it: in the loop, the buffer would be a new
// one in each iteration, and lose what the iteration before left in it.
// CHECK-LABEL: func.func @loop_without_dealloc(
// CHECK:         memref.alloc() : memref<8xf32>
// CHECK:         scf.for
// CHECK-NOT:     memref.alloc()
// CHECK:         } else {
// CHECK:         memref.alloc() : memref<8xf32>
// CHECK:         scf.for
// CHECK-NOT:     memref.alloc()
// CHECK:         return
func.func @loop_without_dealloc(%src: memref<8xf32>, %out: memref<8xf32>) {
  // The next stage uses both input and output. Keep their storage distinct.
  %a = memref.alloca() : memref<8xf32>
  memref.copy %src, %a : memref<8xf32> to memref<8xf32>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %t = memref.alloc() : memref<8xf32>
  linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%out : memref<8xf32>)
  scf.for %i = %c0 to %c3 step %c1 {
    linalg.add ins(%a, %out : memref<8xf32>, memref<8xf32>) outs(%t : memref<8xf32>)
    linalg.add ins(%t, %t : memref<8xf32>, memref<8xf32>) outs(%out : memref<8xf32>)
  }
  return
}

// A buffer allocated before a loop that does not use it is allocated after it.
// CHECK-LABEL: func.func @used_after_loop(
// CHECK-NOT:     memref.alloc()
// CHECK:         scf.for
// CHECK:         memref.alloc() : memref<8xf32>
// CHECK:         memref.dealloc
func.func @used_after_loop(%src: memref<8xf32>, %out: memref<8xf32>) {
  // The next stage uses both input and output. Keep their storage distinct.
  %a = memref.alloca() : memref<8xf32>
  memref.copy %src, %a : memref<8xf32> to memref<8xf32>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %t = memref.alloc() : memref<8xf32>
  linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%out : memref<8xf32>)
  scf.for %i = %c0 to %c3 step %c1 {
    linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%out : memref<8xf32>)
  }
  linalg.add ins(%out, %a : memref<8xf32>, memref<8xf32>) outs(%t : memref<8xf32>)
  linalg.add ins(%t, %a : memref<8xf32>, memref<8xf32>) outs(%out : memref<8xf32>)
  memref.dealloc %t : memref<8xf32>
  return
}
