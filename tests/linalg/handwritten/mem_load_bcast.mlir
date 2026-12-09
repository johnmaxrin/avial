// REQUIRES: tier1, mpi
// DHIR-CATEGORY: broadcast-loop (5x4 producer -> scf.for memref.load+store -> consumer matmul).
// RUN: %run_mpi %s --driver %S/mem_load_bcast_driver.c --np 4

func.func @mem_load_bcast(%a: memref<5x3xf32>, %b: memref<3x4xf32>, %t: memref<5x4xf32>,
                          %copy: memref<5x4xf32>, %x: memref<8x5xf32>, %out: memref<8x4xf32>) {
  linalg.matmul ins(%a, %b : memref<5x3xf32>, memref<3x4xf32>) outs(%t : memref<5x4xf32>)
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %c5 step %c1 {
    scf.for %j = %c0 to %c4 step %c1 {
      %v = memref.load %t[%i, %j] : memref<5x4xf32>
      memref.store %v, %copy[%i, %j] : memref<5x4xf32>
    }
  }
  linalg.matmul ins(%x, %copy : memref<8x5xf32>, memref<5x4xf32>) outs(%out : memref<8x4xf32>)
  return
}
