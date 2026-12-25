// REQUIRES: tier0
// DHIR-CATEGORY: linalg-partitioning (reads in the next iteration of a loop)
// An op's rows are also read in the next iteration, by any op of the loop, itself included. There, a view that is made in
// the loop may be of other rows, though it is the same value in the IR.
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --linalg-to-dhir --distribute-min-work=0 | FileCheck %s

!window = memref<8x4xf32, strided<[4, 1], offset: ?>>
!fixed = memref<8x4xf32, strided<[4, 1], offset: 16>>

// The first op reads the next window, whose last row on each node is another node's.
// CHECK-LABEL: func.func @moving_view(
// CHECK:         memref.subview
// CHECK-COUNT-4: localOutputs = array<i64: 0>, name
// CHECK-COUNT-4: needBroadcast = true
// CHECK-NOT:     localOutputs
// CHECK:         return
func.func @moving_view(%a: memref<8x4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %w = memref.alloc() : memref<24x4xf32>
  %zero = arith.constant 0.0 : f32
  linalg.fill ins(%zero : f32) outs(%w : memref<24x4xf32>)
  %u = memref.alloc() : memref<8x4xf32>
  scf.for %i = %c0 to %c4 step %c1 {
    %v = memref.subview %w[%i, 0] [8, 4] [1, 1] : memref<24x4xf32> to !window
    linalg.add ins(%v, %a : !window, memref<8x4xf32>) outs(%u : memref<8x4xf32>)
    linalg.add ins(%u, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%v : !window)
  }
  return
}

// The same through a copy of the window.
// CHECK-LABEL: func.func @moving_view_copied(
// CHECK:         memref.copy
// CHECK-COUNT-4: needBroadcast = true
// CHECK:         return
func.func @moving_view_copied(%a: memref<8x4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %w = memref.alloc() : memref<24x4xf32>
  %zero = arith.constant 0.0 : f32
  linalg.fill ins(%zero : f32) outs(%w : memref<24x4xf32>)
  %u = memref.alloc() : memref<8x4xf32>
  scf.for %i = %c0 to %c4 step %c1 {
    %v = memref.subview %w[%i, 0] [8, 4] [1, 1] : memref<24x4xf32> to !window
    memref.copy %v, %u : !window to memref<8x4xf32>
    linalg.add ins(%u, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%v : !window)
  }
  return
}

// In the same iteration, the window is the same: nothing is sent for the op that reads it after the one that writes it.
// CHECK-LABEL: func.func @moving_view_same_iteration(
// CHECK:         memref.subview
// CHECK-COUNT-4: localOutputs = array<i64: 0>
// CHECK:         return
func.func @moving_view_same_iteration(%a: memref<8x4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  scf.for %i = %c0 to %c4 step %c1 {
    %w = memref.alloc() : memref<24x4xf32>
    %u = memref.alloc() : memref<8x4xf32>
    %v = memref.subview %w[%i, 0] [8, 4] [1, 1] : memref<24x4xf32> to !window
    linalg.add ins(%a, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%v : !window)
    linalg.add ins(%v, %a : !window, memref<8x4xf32>) outs(%u : memref<8x4xf32>)
    memref.dealloc %u : memref<8x4xf32>
    memref.dealloc %w : memref<24x4xf32>
  }
  return
}

// A view made in the loop that always has the same rows needs no messages.
// CHECK-LABEL: func.func @fixed_view(
// CHECK:         memref.subview
// CHECK-COUNT-4: localOutputs = array<i64: 0>
// CHECK-NOT:     needBroadcast = true
// CHECK:         return
func.func @fixed_view(%a: memref<8x4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %w = memref.alloc() : memref<24x4xf32>
  %zero = arith.constant 0.0 : f32
  linalg.fill ins(%zero : f32) outs(%w : memref<24x4xf32>)
  scf.for %i = %c0 to %c4 step %c1 {
    %v = memref.subview %w[4, 0] [8, 4] [1, 1] : memref<24x4xf32> to !fixed
    linalg.add ins(%v, %a : !fixed, memref<8x4xf32>) outs(%v : !fixed)
  }
  return
}

// The loop's only op reads what it wrote in the last iteration: the buffers are swapped.
// CHECK-LABEL: func.func @swapped(
// CHECK:         arith.select
// CHECK-COUNT-4: needBroadcast = true
// CHECK:         return
func.func @swapped(%m: memref<8x8xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %x = memref.alloc() : memref<8x4xf32>
  %y = memref.alloc() : memref<8x4xf32>
  %zero = arith.constant 0.0 : f32
  linalg.fill ins(%zero : f32) outs(%x : memref<8x4xf32>)
  linalg.fill ins(%zero : f32) outs(%y : memref<8x4xf32>)
  scf.for %i = %c0 to %c4 step %c1 {
    %last = arith.cmpi eq, %i, %c1 : index
    %from = arith.select %last, %x, %y : memref<8x4xf32>
    %to = arith.select %last, %y, %x : memref<8x4xf32>
    linalg.matmul ins(%m, %from : memref<8x8xf32>, memref<8x4xf32>) outs(%to : memref<8x4xf32>)
  }
  return
}

// The reader is in the outer loop, the writer in an inner one.
// CHECK-LABEL: func.func @nested_loops(
// CHECK-COUNT-4: localOutputs = array<i64: 0>, name
// CHECK:         scf.for
// CHECK-COUNT-4: needBroadcast = true
// CHECK:         return
func.func @nested_loops(%m: memref<8x8xf32>, %a: memref<8x4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %x = memref.alloc() : memref<8x4xf32>
  %y = memref.alloc() : memref<8x4xf32>
  %zero = arith.constant 0.0 : f32
  linalg.fill ins(%zero : f32) outs(%x : memref<8x4xf32>)
  linalg.fill ins(%zero : f32) outs(%y : memref<8x4xf32>)
  scf.for %i = %c0 to %c4 step %c1 {
    linalg.matmul ins(%m, %x : memref<8x8xf32>, memref<8x4xf32>) outs(%y : memref<8x4xf32>)
    scf.for %j = %c0 to %c4 step %c1 {
      linalg.add ins(%x, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%x : memref<8x4xf32>)
    }
  }
  return
}
