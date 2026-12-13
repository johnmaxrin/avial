// REQUIRES: tier0
// DHIR-CATEGORY: determinism
// The reads and writes of a replicated or converged loop must each be listed in the order they
// are first accessed. A hash set keyed by pointer could give a different operand order from run
// to run. Memrefs are accessed out of argument order so that a sorted order cannot pass by chance.
// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir | FileCheck %s
// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir --std-to-dhir --lower-replicate | FileCheck %s --check-prefix=TASK

// Three reads (d, b, a) and one write (c).
// CHECK-LABEL: func.func @order
// CHECK: "dhir.replicate"(%arg3, %arg1, %arg0, %arg2) <{operandSegmentSizes = array<i32: 3, 1>}>

// The subviews passed to each task follow the replicate's operand order.
// TASK-LABEL: scheduleName = "order"
// TASK: memref.subview %arg3[0, 0]
// TASK-NEXT: memref.subview %arg1[0, 0]
// TASK-NEXT: memref.subview %arg0[0, 0]
// TASK-NEXT: memref.subview %arg2[0, 0]
func.func @order(%a: memref<16x16xf32>, %b: memref<16x16xf32>, %c: memref<16x16xf32>, %d: memref<16x16xf32>) {
  affine.for %i = 0 to 16 {
    affine.for %j = 0 to 16 {
      %x = affine.load %d[%i, %j] : memref<16x16xf32>
      %y = affine.load %b[%i, %j] : memref<16x16xf32>
      %z = affine.load %a[%i, %j] : memref<16x16xf32>
      %s = arith.addf %x, %y : f32
      %t = arith.addf %s, %z : f32
      affine.store %t, %c[%i, %j] : memref<16x16xf32>
    }
  }
  return
}

// c is both read and written, so it is listed only as a write; the remaining reads keep their order.
// CHECK-LABEL: func.func @read_write
// CHECK: "dhir.replicate"(%arg1, %arg0, %arg2) <{operandSegmentSizes = array<i32: 2, 1>}>

// TASK-LABEL: scheduleName = "read_write"
// TASK: memref.subview %arg1[0, 0]
// TASK-NEXT: memref.subview %arg0[0, 0]
// TASK-NEXT: memref.subview %arg2[0, 0]
func.func @read_write(%a: memref<16x16xf32>, %b: memref<16x16xf32>, %c: memref<16x16xf32>) {
  affine.for %i = 0 to 16 {
    affine.for %j = 0 to 16 {
      %x = affine.load %c[%i, %j] : memref<16x16xf32>
      %y = affine.load %b[%i, %j] : memref<16x16xf32>
      %z = affine.load %a[%i, %j] : memref<16x16xf32>
      %s = arith.addf %x, %y : f32
      %t = arith.addf %s, %z : f32
      affine.store %t, %c[%i, %j] : memref<16x16xf32>
    }
  }
  return
}

// memref.load/memref.store are collected the same way as their affine counterparts.
// CHECK-LABEL: func.func @memref_ops
// CHECK: "dhir.replicate"(%arg1, %arg0, %arg2) <{operandSegmentSizes = array<i32: 2, 1>}>
func.func @memref_ops(%a: memref<16x16xf32>, %b: memref<16x16xf32>, %c: memref<16x16xf32>) {
  affine.for %i = 0 to 16 {
    affine.for %j = 0 to 16 {
      %y = memref.load %b[%i, %j] : memref<16x16xf32>
      %z = memref.load %a[%i, %j] : memref<16x16xf32>
      %t = arith.addf %y, %z : f32
      memref.store %t, %c[%i, %j] : memref<16x16xf32>
    }
  }
  return
}

// A time loop over three independent loops becomes a converge. Its writes are c, a, b in order of
// first store, and a, b, c are dropped from its reads, leaving only d.
// CHECK-LABEL: func.func @converge
// CHECK: "dhir.converge"(%arg3, %arg2, %arg0, %arg1) <{operandSegmentSizes = array<i32: 1, 3>}>
// CHECK: "dhir.replicate"(%arg3, %arg1, %arg2) <{operandSegmentSizes = array<i32: 2, 1>}>
func.func @converge(%a: memref<16x16xf32>, %b: memref<16x16xf32>, %c: memref<16x16xf32>, %d: memref<16x16xf32>) {
  affine.for %t = 0 to 4 {
    affine.for %i = 0 to 16 {
      affine.for %j = 0 to 16 {
        %x = affine.load %d[%i, %j] : memref<16x16xf32>
        %y = affine.load %b[%i, %j] : memref<16x16xf32>
        %s = arith.addf %x, %y : f32
        affine.store %s, %c[%i, %j] : memref<16x16xf32>
      }
    }
    affine.for %i = 0 to 16 {
      affine.for %j = 0 to 16 {
        %x = affine.load %c[%i, %j] : memref<16x16xf32>
        affine.store %x, %a[%i, %j] : memref<16x16xf32>
      }
    }
    affine.for %i = 0 to 16 {
      affine.for %j = 0 to 16 {
        %x = affine.load %a[%i, %j] : memref<16x16xf32>
        affine.store %x, %b[%i, %j] : memref<16x16xf32>
      }
    }
  }
  return
}
