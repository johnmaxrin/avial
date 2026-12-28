// REQUIRES: tier0
// DHIR-CATEGORY: linalg-partitioning
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --linalg-to-dhir --distribute-min-work=0 | FileCheck %s
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=MPI
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --linalg-to-dhir --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=TINY

memref.global "private" constant @left : memref<4x2xf32> = dense<2.0>

// Two slabs along a non-leading dimension cover the fresh allocation.
// The input on the right reaches a split through a second, padded copy.
// The default tiny root reader needs no peer snapshot.
// CHECK-LABEL: func.func @join_then_pad(
// CHECK-COUNT-2: partitioned = true
// MPI-LABEL: func.func @join_then_pad(
// MPI: memref.copy %arg0, %[[PACK:.*]] :
// MPI: call @dhir_comm_bcast(
// MPI: memref.copy %[[PACK]],
// MPI-NOT: call @dhir_comm_bcast(
// MPI: return
// TINY-LABEL: func.func @join_then_pad(
// TINY-NOT: call @dhir_comm_bcast(
// TINY: return
func.func @join_then_pad(%x: memref<4x2xf32>, %out: memref<4x6xf32>) {
  %a = memref.get_global @left : memref<4x2xf32>
  %t = memref.alloc() : memref<4x4xf32>
  %l = memref.subview %t[0, 0] [4, 2] [1, 1] : memref<4x4xf32> to memref<4x2xf32, strided<[4, 1]>>
  memref.copy %a, %l : memref<4x2xf32> to memref<4x2xf32, strided<[4, 1]>>
  %r = memref.subview %t[0, 2] [4, 2] [1, 1] : memref<4x4xf32> to memref<4x2xf32, strided<[4, 1], offset: 2>>
  memref.copy %x, %r : memref<4x2xf32> to memref<4x2xf32, strided<[4, 1], offset: 2>>
  %p = memref.alloc() : memref<4x6xf32>
  %zero = arith.constant 0.0 : f32
  linalg.fill ins(%zero : f32) outs(%p : memref<4x6xf32>)
  %v = memref.subview %p[0, 1] [4, 4] [1, 1] : memref<4x6xf32> to memref<4x4xf32, strided<[6, 1], offset: 1>>
  memref.copy %t, %v : memref<4x4xf32> to memref<4x4xf32, strided<[6, 1], offset: 1>>
  linalg.add ins(%p, %p : memref<4x6xf32>, memref<4x6xf32>) outs(%out : memref<4x6xf32>)
  memref.dealloc %p : memref<4x6xf32>
  memref.dealloc %t : memref<4x4xf32>
  return
}

// Private initialization cannot clobber an explicit entry promise.
// CHECK-LABEL: func.func @common_input(
// CHECK-COUNT-2: partitioned = true
// MPI-LABEL: func.func @common_input(
// MPI-NOT: call @dhir_comm_bcast(
// MPI: return
func.func @common_input(%x: memref<4x2xf32> {dhir.replicated}, %out: memref<4x4xf32>) {
  %t = memref.alloc() : memref<4x4xf32>
  %zero = arith.constant 0.0 : f32
  linalg.fill ins(%zero : f32) outs(%t : memref<4x4xf32>)
  %l = memref.subview %t[0, 0] [4, 2] [1, 1] : memref<4x4xf32> to memref<4x2xf32, strided<[4, 1]>>
  memref.copy %x, %l : memref<4x2xf32> to memref<4x2xf32, strided<[4, 1]>>
  linalg.add ins(%t, %t : memref<4x4xf32>, memref<4x4xf32>) outs(%out : memref<4x4xf32>)
  memref.dealloc %t : memref<4x4xf32>
  return
}

// A missing slab, an overlap of the same total volume, an intervening
// clobber and a source without a definition each defeat the proof.
// CHECK-LABEL: func.func @incomplete(
// CHECK-NOT: partitioned = true
// CHECK-COUNT-4: partitioned = false
// CHECK-NOT: partitioned = true
// CHECK: return
func.func @incomplete(%out: memref<4x4xf32>) {
  %a = memref.get_global @left : memref<4x2xf32>
  %t = memref.alloc() : memref<4x4xf32>
  %u = memref.alloc() : memref<4x2xf32>
  %zero = arith.constant 0.0 : f32
  %c0 = arith.constant 0 : index
  %l = memref.subview %t[0, 0] [4, 2] [1, 1] : memref<4x4xf32> to memref<4x2xf32, strided<[4, 1]>>
  %m = memref.subview %t[0, 1] [4, 2] [1, 1] : memref<4x4xf32> to memref<4x2xf32, strided<[4, 1], offset: 1>>
  %r = memref.subview %t[0, 2] [4, 2] [1, 1] : memref<4x4xf32> to memref<4x2xf32, strided<[4, 1], offset: 2>>
  memref.copy %a, %l : memref<4x2xf32> to memref<4x2xf32, strided<[4, 1]>>
  linalg.add ins(%t, %t : memref<4x4xf32>, memref<4x4xf32>) outs(%out : memref<4x4xf32>)
  memref.copy %a, %m : memref<4x2xf32> to memref<4x2xf32, strided<[4, 1], offset: 1>>
  memref.copy %a, %r : memref<4x2xf32> to memref<4x2xf32, strided<[4, 1], offset: 2>>
  linalg.add ins(%t, %t : memref<4x4xf32>, memref<4x4xf32>) outs(%out : memref<4x4xf32>)
  memref.copy %a, %l : memref<4x2xf32> to memref<4x2xf32, strided<[4, 1]>>
  memref.store %zero, %t[%c0, %c0] : memref<4x4xf32>
  memref.copy %a, %r : memref<4x2xf32> to memref<4x2xf32, strided<[4, 1], offset: 2>>
  linalg.add ins(%t, %t : memref<4x4xf32>, memref<4x4xf32>) outs(%out : memref<4x4xf32>)
  memref.copy %u, %l : memref<4x2xf32> to memref<4x2xf32, strided<[4, 1]>>
  memref.copy %a, %r : memref<4x2xf32> to memref<4x2xf32, strided<[4, 1], offset: 2>>
  linalg.add ins(%t, %t : memref<4x4xf32>, memref<4x4xf32>) outs(%out : memref<4x4xf32>)
  memref.dealloc %t : memref<4x4xf32>
  memref.dealloc %u : memref<4x2xf32>
  return
}

// A caller-buffer write ends the promise, even inside a disjointness guard.
// The snapshot must reflect the current input at the copy site.
// CHECK-LABEL: func.func @changed_input(
// CHECK-COUNT-2: partitioned = true
// MPI-LABEL: func.func @changed_input(
// MPI: memref.store {{.*}}, %arg0[
// MPI: memref.copy %arg0, %[[CHANGED:.*]] :
// MPI: call @dhir_comm_bcast(
// MPI: memref.copy %[[CHANGED]],
func.func @changed_input(%x: memref<4x2xf32> {dhir.replicated}, %s: f32, %out: memref<4x2xf32>) {
  %c0 = arith.constant 0 : index
  %t = memref.alloc() : memref<4x2xf32>
  memref.store %s, %x[%c0, %c0] : memref<4x2xf32>
  memref.copy %x, %t : memref<4x2xf32> to memref<4x2xf32>
  linalg.add ins(%t, %t : memref<4x2xf32>, memref<4x2xf32>) outs(%out : memref<4x2xf32>)
  memref.dealloc %t : memref<4x2xf32>
  return
}

// An earlier view with a later serial observer keeps rank-local data. A
// distributed read cannot substitute node zero's snapshot for that observer.
// CHECK-LABEL: func.func @local_observer(
// CHECK-NOT: partitioned = true
// CHECK: partitioned = false
// MPI-LABEL: func.func @local_observer(
// MPI-NOT: call @dhir_comm_bcast(
// MPI: return
func.func @local_observer(%x: memref<4x2xf32>, %out: memref<4x2xf32>, %local: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  %t = memref.alloc() : memref<4x2xf32>
  %v = memref.subview %t[0, 0] [1, 2] [1, 1] : memref<4x2xf32> to memref<1x2xf32, strided<[2, 1]>>
  memref.copy %x, %t : memref<4x2xf32> to memref<4x2xf32>
  linalg.add ins(%t, %t : memref<4x2xf32>, memref<4x2xf32>) outs(%out : memref<4x2xf32>)
  %value = memref.load %v[%c0, %c0] : memref<1x2xf32, strided<[2, 1]>>
  memref.store %value, %local[%c0] : memref<1xf32>
  memref.dealloc %t : memref<4x2xf32>
  return
}
