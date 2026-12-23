// REQUIRES: tier1, mpi
// DHIR-CATEGORY: node-to-node communication (reads in the next iteration of a loop)
// What an op writes in one iteration is read in the next one through a view of other rows, or from the other one of two
// buffers. A view that is made in the loop is one value for the compiler, but not the same rows each time; and an op may
// read what it wrote itself. Before, nodes read rows that they did not have.
// RUN: %run_mpi %s --driver %S/next_iteration_driver.c --np 1 --config %configs/system_config_1_cpu.json
// RUN: %run_mpi %s --driver %S/next_iteration_driver.c --np 2 --config %configs/system_config_2_cpu.json
// RUN: %run_mpi %s --driver %S/next_iteration_driver.c --np 3 --config %configs/system_config_3_cpu.json
// RUN: %run_mpi %s --driver %S/next_iteration_driver.c --np 4 --config %config_4_costs
// RUN: env DHIR_DISTRIBUTE_MIN_WORK=32768 %run_mpi %s --driver %S/next_iteration_driver.c --np 2 --config %configs/system_config_2_cpu.json

!window = memref<8xi32, strided<[1], offset: ?>>
!step = memref<8x4xi32, strided<[4, 1], offset: ?>>

// The window moves by one row per iteration: %u = window + a, window = %u + a.
func.func @sliding(%a: memref<8xi32>, %u: memref<8xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %zero = arith.constant 0 : i32
  %t = memref.alloc() : memref<16xi32>
  linalg.fill ins(%zero : i32) outs(%t : memref<16xi32>)
  scf.for %i = %c0 to %c4 step %c1 {
    %v = memref.subview %t[%i] [8] [1] : memref<16xi32> to !window
    linalg.add ins(%v, %a : !window, memref<8xi32>) outs(%u : memref<8xi32>)
    linalg.add ins(%u, %a : memref<8xi32>, memref<8xi32>) outs(%v : !window)
  }
  memref.dealloc %t : memref<16xi32>
  return
}

// The same, with the window copied before it is read.
func.func @sliding_copy(%a: memref<8xi32>, %u: memref<8xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %zero = arith.constant 0 : i32
  %t = memref.alloc() : memref<16xi32>
  %b = memref.alloc() : memref<8xi32>
  linalg.fill ins(%zero : i32) outs(%t : memref<16xi32>)
  scf.for %i = %c0 to %c4 step %c1 {
    %v = memref.subview %t[%i] [8] [1] : memref<16xi32> to !window
    memref.copy %v, %b : !window to memref<8xi32>
    linalg.add ins(%b, %a : memref<8xi32>, memref<8xi32>) outs(%u : memref<8xi32>)
    linalg.add ins(%u, %a : memref<8xi32>, memref<8xi32>) outs(%v : !window)
  }
  memref.dealloc %t : memref<16xi32>
  memref.dealloc %b : memref<8xi32>
  return
}

// Four times x += m * x, from one buffer to the other and back; the loop's only op reads what it wrote. The sum is one
// task on node 0.
func.func @swapped(%m: memref<8x8xi32>, %in: memref<8x4xi32>, %sum: memref<i32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %zero = arith.constant 0 : i32
  %x = memref.alloc() : memref<8x4xi32>
  %y = memref.alloc() : memref<8x4xi32>
  memref.copy %in, %x : memref<8x4xi32> to memref<8x4xi32>
  linalg.fill ins(%zero : i32) outs(%y : memref<8x4xi32>)
  scf.for %t = %c0 to %c4 step %c1 {
    %r = arith.remui %t, %c2 : index
    %even = arith.cmpi eq, %r, %c0 : index
    %from = arith.select %even, %x, %y : memref<8x4xi32>
    %to = arith.select %even, %y, %x : memref<8x4xi32>
    linalg.matmul ins(%m, %from : memref<8x8xi32>, memref<8x4xi32>) outs(%to : memref<8x4xi32>)
  }
  linalg.fill ins(%zero : i32) outs(%sum : memref<i32>)
  linalg.reduce { arith.addi } ins(%x : memref<8x4xi32>) outs(%sum : memref<i32>) dimensions = [0, 1]
  memref.dealloc %x : memref<8x4xi32>
  memref.dealloc %y : memref<8x4xi32>
  return
}

// u[t + 1] = m * u[t]: the op writes and reads views of one buffer.
func.func @time_steps(%m: memref<8x8xi32>, %in: memref<8x4xi32>, %sum: memref<i32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %zero = arith.constant 0 : i32
  %u = memref.alloc() : memref<4x8x4xi32>
  linalg.fill ins(%zero : i32) outs(%u : memref<4x8x4xi32>)
  %first = memref.subview %u[0, 0, 0] [1, 8, 4] [1, 1, 1] : memref<4x8x4xi32> to memref<8x4xi32, strided<[4, 1]>>
  memref.copy %in, %first : memref<8x4xi32> to memref<8x4xi32, strided<[4, 1]>>
  scf.for %t = %c0 to %c3 step %c1 {
    %n = arith.addi %t, %c1 : index
    %from = memref.subview %u[%t, 0, 0] [1, 8, 4] [1, 1, 1] : memref<4x8x4xi32> to !step
    %to = memref.subview %u[%n, 0, 0] [1, 8, 4] [1, 1, 1] : memref<4x8x4xi32> to !step
    linalg.matmul ins(%m, %from : memref<8x8xi32>, !step) outs(%to : !step)
  }
  linalg.fill ins(%zero : i32) outs(%sum : memref<i32>)
  linalg.reduce { arith.addi } ins(%u : memref<4x8x4xi32>) outs(%sum : memref<i32>) dimensions = [0, 1, 2]
  memref.dealloc %u : memref<4x8x4xi32>
  return
}
