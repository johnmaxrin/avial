// REQUIRES: tier1, mpi
// DHIR-CATEGORY: node-to-node communication
// Tasks write 4 of the 8 columns of %out, one row per node: the rows move one by
// one, and the other columns keep what each rank had there. Only node 0 gets
// @cols' rows; the matmul of @cols_everywhere reads them on every node.
// RUN: %run_mpi %s --driver %S/exchange_cols_driver.c --np 3 --config %configs/system_config_3_cpu.json | FileCheck %s
// CHECK: PASS

func.func @cols(%a: memref<3x4xf32>, %out: memref<3x8xf32>) {
  %v = memref.subview %out[0, 0] [3, 4] [1, 1] : memref<3x8xf32> to memref<3x4xf32, strided<[8, 1]>>
  linalg.add ins(%a, %a : memref<3x4xf32>, memref<3x4xf32>) outs(%v : memref<3x4xf32, strided<[8, 1]>>)
  return
}

func.func @cols_everywhere(%a: memref<3x4xf32>, %m: memref<3x3xf32>, %out: memref<3x8xf32>, %p: memref<3x4xf32>) {
  %v = memref.subview %out[0, 0] [3, 4] [1, 1] : memref<3x8xf32> to memref<3x4xf32, strided<[8, 1]>>
  linalg.add ins(%a, %a : memref<3x4xf32>, memref<3x4xf32>) outs(%v : memref<3x4xf32, strided<[8, 1]>>)
  linalg.matmul ins(%m, %v : memref<3x3xf32>, memref<3x4xf32, strided<[8, 1]>>) outs(%p : memref<3x4xf32>)
  return
}
