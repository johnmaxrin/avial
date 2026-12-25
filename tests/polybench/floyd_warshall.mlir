// REQUIRES: tier1, mpi
// DHIR-CATEGORY: Polybench
// Shortest paths between all pairs. Iteration k reads row and column k of the matrix it updates, so nothing is split.
// RUN: %run_mpi %s --driver %S/floyd_warshall_driver.c --np 1
// RUN: %run_mpi %s --driver %S/floyd_warshall_driver.c --np 3
// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir 2>/dev/null | FileCheck %s

// CHECK-NOT: "dhir.
module {
  func.func @kernel_floyd_warshall(%arg0: i32, %arg1: memref<?x14xf32>)  {
    affine.for %arg2 = 0 to 14 {
      affine.for %arg3 = 0 to 14 {
        affine.for %arg4 = 0 to 14 {
          %0 = affine.load %arg1[%arg3, %arg4] : memref<?x14xf32>
          %1 = affine.load %arg1[%arg3, %arg2] : memref<?x14xf32>
          %2 = affine.load %arg1[%arg2, %arg4] : memref<?x14xf32>
          %3 = arith.addf %1, %2 : f32
          %4 = arith.cmpf olt, %0, %3 : f32
          %5 = scf.if %4 -> (f32) {
            %6 = affine.load %arg1[%arg3, %arg4] : memref<?x14xf32>
            scf.yield %6 : f32
          } else {
            %6 = affine.load %arg1[%arg3, %arg2] : memref<?x14xf32>
            %7 = affine.load %arg1[%arg2, %arg4] : memref<?x14xf32>
            %8 = arith.addf %6, %7 : f32
            scf.yield %8 : f32
          }
          affine.store %5, %arg1[%arg3, %arg4] : memref<?x14xf32>
        }
      }
    }
    return
  }
}
