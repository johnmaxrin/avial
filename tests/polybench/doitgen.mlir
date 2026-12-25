// REQUIRES: tier1, mpi
// DHIR-CATEGORY: Polybench
// Multiplies each A[r][q] by C4 through the buffer sum. The loop over r is split.
// RUN: %run_mpi %s --driver %S/doitgen_driver.c --np 1
// RUN: %run_mpi %s --driver %S/doitgen_driver.c --np 3
// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir 2>/dev/null | FileCheck %s

// CHECK-COUNT-1: "dhir.replicate"
// CHECK-NOT: "dhir.replicate"
module {
  func.func @kernel_doitgen(%arg0: i32, %arg1: i32, %arg2: i32, %arg3: memref<?x6x8xf32>, %arg4: memref<?x8xf32>, %arg5: memref<?x6x8xf32>)  {
    %cst = arith.constant 0.000000e+00 : f32
    affine.for %arg6 = 0 to 7 {
      affine.for %arg7 = 0 to 4 {
        affine.for %arg8 = 0 to 5 {
          affine.store %cst, %arg5[%arg6, %arg7, %arg8] : memref<?x6x8xf32>
          affine.for %arg9 = 0 to 5 {
            %0 = affine.load %arg5[%arg6, %arg7, %arg8] : memref<?x6x8xf32>
            %1 = affine.load %arg3[%arg6, %arg7, %arg9] : memref<?x6x8xf32>
            %2 = affine.load %arg4[%arg9, %arg8] : memref<?x8xf32>
            %3 = arith.mulf %1, %2 : f32
            %4 = arith.addf %0, %3 : f32
            affine.store %4, %arg5[%arg6, %arg7, %arg8] : memref<?x6x8xf32>
          }
        }
        affine.for %arg8 = 0 to 8 {
          %0 = affine.load %arg5[%arg6, %arg7, %arg8] : memref<?x6x8xf32>
          affine.store %0, %arg3[%arg6, %arg7, %arg8] : memref<?x6x8xf32>
        }
      }
    }
    return
  }
}
