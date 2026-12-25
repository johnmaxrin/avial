// REQUIRES: tier0
// DHIR-CATEGORY: depgraph-regression (a loop's stores through a buffer value defined inside it)
// A top-level loop stores into %a (or the global @g) through a value defined inside it that is not a view. It must
// run between the task that writes %a and the one that reads it, not be hoisted into the prologue as a pure op.
// tests/linalg/handwritten/loop_store_through_alias.mlir runs the first two end to end (dhir-bufferize would CSE the
// third's memref.get_global out of the loop).
// RUN: %dhir_opt %s %config_4_cpu --std-to-dhir --linalg-to-dhir --distribute-min-work=0 --dhir-to-mpi --skip-mpi-init | FileCheck %s

memref.global "private" @g : memref<16xf32> = dense<0.0>

// CHECK-LABEL: func.func @through_select(
// CHECK:         call @dhir_comm_gather(
// CHECK:         scf.for
// CHECK-NEXT:      arith.select
// CHECK-NEXT:      memref.store %cst
// CHECK:         call @dhir_comm_gather(
func.func @through_select(%x: memref<16xf32>, %a: memref<16xf32>, %b: memref<16xf32>, %y: memref<16xf32>,
                          %c: i1) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %f = arith.constant 7.0 : f32
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%a : memref<16xf32>)
  scf.for %i = %c0 to %c16 step %c1 {
    %s = arith.select %c, %a, %b : memref<16xf32>
    memref.store %f, %s[%i] : memref<16xf32>
  }
  linalg.add ins(%a, %a : memref<16xf32>, memref<16xf32>) outs(%y : memref<16xf32>)
  return
}

// CHECK-LABEL: func.func @through_if(
// CHECK:         call @dhir_comm_gather(
// CHECK:         scf.for
// CHECK-NEXT:      scf.if
// CHECK:           memref.store %cst
// CHECK:         call @dhir_comm_gather(
func.func @through_if(%x: memref<16xf32>, %a: memref<16xf32>, %b: memref<16xf32>, %y: memref<16xf32>, %c: i1) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %f = arith.constant 7.0 : f32
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%a : memref<16xf32>)
  scf.for %i = %c0 to %c16 step %c1 {
    %s = scf.if %c -> memref<16xf32> {
      scf.yield %a : memref<16xf32>
    } else {
      scf.yield %b : memref<16xf32>
    }
    memref.store %f, %s[%i] : memref<16xf32>
  }
  linalg.add ins(%a, %a : memref<16xf32>, memref<16xf32>) outs(%y : memref<16xf32>)
  return
}

// A global the loop takes itself is not the loop's own buffer.
// With no separation proof between the global and an entry descriptor,
// the three remote owners send their slices in separate levels.
// CHECK-LABEL: func.func @through_global(
// CHECK-COUNT-3: mpi.send
// CHECK:         scf.for
// CHECK-NEXT:      memref.get_global @g
// CHECK-NEXT:      memref.store %cst
// CHECK-COUNT-3: mpi.send
func.func @through_global(%x: memref<16xf32>, %y: memref<16xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %f = arith.constant 7.0 : f32
  %g = memref.get_global @g : memref<16xf32>
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%g : memref<16xf32>)
  scf.for %i = %c0 to %c16 step %c1 {
    %g1 = memref.get_global @g : memref<16xf32>
    memref.store %f, %g1[%i] : memref<16xf32>
  }
  linalg.add ins(%g, %g : memref<16xf32>, memref<16xf32>) outs(%y : memref<16xf32>)
  return
}

// The loop loads the memref it stores into from %box: the stored buffer cannot be traced, and is none the loop uses
// from outside (only %box), so it may be any buffer. The loop must come after rank 0 has gathered the second op's
// rows of %a, or they overwrite its stores.
// Keep the slot itself disjoint from the outputs so no broadcast of a
// possibly aliased external descriptor is required to load the handle.
// CHECK-LABEL: func.func @through_box(
// CHECK:         call @dhir_comm_gather(
// CHECK-NOT:     scf.for %{{.*}} to %c16
// CHECK:         call @dhir_comm_gather(
// CHECK:         scf.for
// CHECK-NEXT:      memref.load %{{.*}}[%c0] : memref<1xmemref<16xf32>>
// CHECK-NEXT:      memref.store %cst
// CHECK-NEXT:    }
// CHECK-NOT:     call
// CHECK:         scf.if
// CHECK:         call @dhir_comm_gather(
// CHECK-NOT:     call
// CHECK:         mpi.barrier
func.func @through_box(%x: memref<16xf32>, %t: memref<16xf32>, %a: memref<16xf32>, %y: memref<16xf32>) {
  %box = memref.alloca() : memref<1xmemref<16xf32>>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %f = arith.constant 7.0 : f32
  memref.store %a, %box[%c0] : memref<1xmemref<16xf32>>
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%t : memref<16xf32>)
  linalg.add ins(%t, %t : memref<16xf32>, memref<16xf32>) outs(%a : memref<16xf32>)
  scf.for %i = %c0 to %c16 step %c1 {
    %m = memref.load %box[%c0] : memref<1xmemref<16xf32>>
    memref.store %f, %m[%i] : memref<16xf32>
  }
  linalg.add ins(%a, %a : memref<16xf32>, memref<16xf32>) outs(%y : memref<16xf32>)
  return
}
