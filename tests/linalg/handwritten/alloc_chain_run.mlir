// REQUIRES: tier1, mpi
// DHIR-CATEGORY: memory
// Buffers allocated and freed between a chain's ops, instead of all at the
// start: one first used by an op, one by a copy, and one through a view of it.
// The results stay right over repeated calls.
// RUN: %run_mpi %s --driver %S/alloc_chain_run_driver.c --np 2 --config %configs/system_config_2_cpu.json | FileCheck %s
// CHECK: PASS

func.func @chain(%a: memref<6x4xf32>, %out: memref<6x4xf32>) {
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
