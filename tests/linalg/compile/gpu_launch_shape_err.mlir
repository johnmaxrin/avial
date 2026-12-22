// REQUIRES: tier0
// DHIR-CATEGORY: gpu-kernels
// A GPU task whose loop nest has two dimensions with more than 65535 tiles
// cannot be launched: only the grid's x allows more blocks.
// RUN: not %dhir_opt %s %config_1_gpu --linalg-to-dhir --std-to-dhir --dhir-to-mpi -o /dev/null 2>&1 | FileCheck %s
// CHECK: error: the GPU task's loop nest needs 70000 x 70000 x 1 blocks, of which 70000 in the grid's z dimension, where CUDA allows at most 65535

func.func @too_big(%a: memref<70000x70000x256xf32>, %b: memref<70000x70000x256xf32>, %o: memref<70000x70000x256xf32>) {
  linalg.add ins(%a, %b : memref<70000x70000x256xf32>, memref<70000x70000x256xf32>) outs(%o : memref<70000x70000x256xf32>)
  return
}
