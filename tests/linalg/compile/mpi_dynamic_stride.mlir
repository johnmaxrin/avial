// REQUIRES: tier0
// DHIR-CATEGORY: mpi-lowering
// Dynamic strides can't be checked statically, so each MPI transfer gets a runtime contiguity assert.
// RUN: %dhir_opt %s %config_4_cpu --std-to-dhir --linalg-to-dhir --dhir-to-mpi --skip-mpi-init | FileCheck %s

// CHECK-LABEL: func.func @dyn_out
// CHECK: memref.extract_strided_metadata
// CHECK: cf.assert %{{.*}}, "dhir: non-contiguous memref passed to an MPI transfer"
// CHECK: mpi.recv
func.func @dyn_out(%a: memref<8x5xf32>, %b: memref<5x6xf32>,
                   %c: memref<8x6xf32, strided<[?, ?], offset: ?>>) {
  linalg.matmul ins(%a, %b : memref<8x5xf32>, memref<5x6xf32>)
                outs(%c : memref<8x6xf32, strided<[?, ?], offset: ?>>)
  return
}
