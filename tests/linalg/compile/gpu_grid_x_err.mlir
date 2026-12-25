// REQUIRES: tier0
// DHIR-CATEGORY: gpu-kernels
// A GPU task whose loop nest needs more blocks than the grid's x dimension
// allows cannot be launched; the error names x and its limit. Before, it always
// gave the limit of y and z.
// RUN: not %dhir_opt %s %config_1_gpu --linalg-to-dhir --std-to-dhir --dhir-to-mpi -o /dev/null 2>&1 | FileCheck %s
// CHECK: error: the GPU task's loop nest needs 4294967296 blocks, of which 4294967296 in the grid's x dimension, where CUDA allows at most 2147483647

func.func @long(%a: memref<1099511627776xf32>, %o: memref<1099511627776xf32>) {
  linalg.add ins(%a, %a : memref<1099511627776xf32>, memref<1099511627776xf32>) outs(%o : memref<1099511627776xf32>)
  return
}
