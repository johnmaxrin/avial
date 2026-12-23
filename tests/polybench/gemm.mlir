// REQUIRES: tier1, mpi
// DHIR-CATEGORY: Polybench
// C = A B.
// RUN: %run_mpi %s --driver %S/gemm_driver.c --np 1
// RUN: %run_mpi %s --driver %S/gemm_driver.c --np 3
// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir 2>/dev/null | FileCheck %s

// CHECK-COUNT-1: "dhir.replicate"
// CHECK-NOT: "dhir.replicate"
module {
  func.func @matmul(%arg0: i32, %arg1: i32, %arg2: i32, %arg3: memref<?x11xf32>, %arg4: memref<?x7xf32>, %arg5: memref<?x7xf32>) {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = arith.index_cast %arg0 : i32 to index
    %1 = arith.index_cast %arg1 : i32 to index
    %2 = arith.index_cast %arg2 : i32 to index
    affine.for %arg6 = 0 to 13 {
      affine.for %arg7 = 0 to 7 {
        affine.store %cst, %arg5[%arg6, %arg7] : memref<?x7xf32>
        affine.for %arg8 = 0 to 11 {
          %3 = affine.load %arg3[%arg6, %arg8] : memref<?x11xf32>
          %4 = affine.load %arg4[%arg8, %arg7] : memref<?x7xf32>
          %5 = arith.mulf %3, %4 : f32
          %6 = affine.load %arg5[%arg6, %arg7] : memref<?x7xf32>
          %7 = arith.addf %6, %5 : f32
          affine.store %7, %arg5[%arg6, %arg7] : memref<?x7xf32>
        }
      }
    }
    return
  }
}
