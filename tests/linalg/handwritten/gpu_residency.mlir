// REQUIRES: tier1, mpi
// DHIR-CATEGORY: GPU tasks under the mock GPU runtime
// Programs whose GPU tasks share data; gpu_residency.test counts their copies.
// The same programs on CPU nodes, whose results are checked.
// RUN: %run_mpi %s --driver %S/gpu_residency_driver.c --np 1
// RUN: %run_mpi %s --driver %S/gpu_residency_driver.c --np 3

memref.global "private" constant @weights : memref<8x8xf32> = dense<[
  [1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, -1.0],
  [1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, -1.0],
  [1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, -1.0],
  [1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, -1.0],
  [1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, -1.0],
  [1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, -1.0],
  [1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, -1.0],
  [1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, -1.0]
]>

// Three tasks: the second and the third read what the one before wrote.
func.func @chain(%a: memref<8x8xf32>, %o: memref<8x8xf32>) {
  %w = memref.get_global @weights : memref<8x8xf32>
  %t = memref.alloc() : memref<8x8xf32>
  %u = memref.alloc() : memref<8x8xf32>
  linalg.add ins(%a, %w : memref<8x8xf32>, memref<8x8xf32>) outs(%t : memref<8x8xf32>)
  linalg.mul ins(%t, %w : memref<8x8xf32>, memref<8x8xf32>) outs(%u : memref<8x8xf32>)
  linalg.sub ins(%u, %t : memref<8x8xf32>, memref<8x8xf32>) outs(%o : memref<8x8xf32>)
  memref.dealloc %t : memref<8x8xf32>
  memref.dealloc %u : memref<8x8xf32>
  return
}

// The host writes an element of a buffer between two tasks, then reads one.
func.func @host_between(%a: memref<8x8xf32>, %o: memref<8x8xf32>, %x: f32) {
  %c0 = arith.constant 0 : index
  %c3 = arith.constant 3 : index
  %t = memref.alloc() : memref<8x8xf32>
  linalg.add ins(%a, %a : memref<8x8xf32>, memref<8x8xf32>) outs(%t : memref<8x8xf32>)
  memref.store %x, %t[%c0, %c3] : memref<8x8xf32>
  linalg.mul ins(%t, %t : memref<8x8xf32>, memref<8x8xf32>) outs(%o : memref<8x8xf32>)
  %y = memref.load %o[%c0, %c3] : memref<8x8xf32>
  memref.store %y, %a[%c0, %c0] : memref<8x8xf32>
  memref.dealloc %t : memref<8x8xf32>
  return
}

// Rows 0-3 and 2-5 of one buffer.
func.func @views(%a: memref<8x8xf32>, %o: memref<4x8xf32>) {
  %top = memref.subview %a[0, 0] [4, 8] [1, 1] : memref<8x8xf32> to memref<4x8xf32, strided<[8, 1]>>
  %middle = memref.subview %a[2, 0] [4, 8] [1, 1] : memref<8x8xf32> to memref<4x8xf32, strided<[8, 1], offset: 16>>
  linalg.add ins(%o, %o : memref<4x8xf32>, memref<4x8xf32>) outs(%top : memref<4x8xf32, strided<[8, 1]>>)
  linalg.mul ins(%middle, %middle : memref<4x8xf32, strided<[8, 1], offset: 16>>, memref<4x8xf32, strided<[8, 1], offset: 16>>) outs(%o : memref<4x8xf32>)
  return
}

// Copies what a task wrote to rows 1-6 and columns 1-6 of a buffer of zeros, as
// a padded convolution does.
func.func @padded(%a: memref<6x6xf32>, %o: memref<8x8xf32>, %x: f32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %t = memref.alloc() : memref<6x6xf32>
  %p = memref.alloc() : memref<8x8xf32>
  linalg.add ins(%a, %a : memref<6x6xf32>, memref<6x6xf32>) outs(%t : memref<6x6xf32>)
  scf.for %i = %c0 to %c8 step %c1 {
    scf.for %j = %c0 to %c8 step %c1 {
      memref.store %x, %p[%i, %j] : memref<8x8xf32>
    }
  }
  %inside = memref.subview %p[1, 1] [6, 6] [1, 1] : memref<8x8xf32> to memref<6x6xf32, strided<[8, 1], offset: 9>>
  memref.copy %t, %inside : memref<6x6xf32> to memref<6x6xf32, strided<[8, 1], offset: 9>>
  linalg.mul ins(%p, %p : memref<8x8xf32>, memref<8x8xf32>) outs(%o : memref<8x8xf32>)
  memref.dealloc %t : memref<6x6xf32>
  memref.dealloc %p : memref<8x8xf32>
  return
}

// The host writes a buffer in every iteration, before the task that reads it.
func.func @loop(%a: memref<8x8xf32>, %o: memref<8x8xf32>, %x: f32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  scf.for %i = %c0 to %c3 step %c1 {
    memref.store %x, %a[%i, %i] : memref<8x8xf32>
    linalg.add ins(%a, %a : memref<8x8xf32>, memref<8x8xf32>) outs(%o : memref<8x8xf32>)
  }
  return
}

// Copies all of what a task wrote to rows 2-5 of a larger buffer.
func.func @part(%a: memref<4x8xf32>, %o: memref<8x8xf32>, %x: f32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %t = memref.alloc() : memref<4x8xf32>
  %p = memref.alloc() : memref<8x8xf32>
  linalg.add ins(%a, %a : memref<4x8xf32>, memref<4x8xf32>) outs(%t : memref<4x8xf32>)
  scf.for %i = %c0 to %c8 step %c1 {
    scf.for %j = %c0 to %c8 step %c1 {
      memref.store %x, %p[%i, %j] : memref<8x8xf32>
    }
  }
  %rows = memref.subview %p[2, 0] [4, 8] [1, 1] : memref<8x8xf32> to memref<4x8xf32, strided<[8, 1], offset: 16>>
  memref.copy %t, %rows : memref<4x8xf32> to memref<4x8xf32, strided<[8, 1], offset: 16>>
  linalg.mul ins(%p, %p : memref<8x8xf32>, memref<8x8xf32>) outs(%o : memref<8x8xf32>)
  memref.dealloc %t : memref<4x8xf32>
  memref.dealloc %p : memref<8x8xf32>
  return
}
