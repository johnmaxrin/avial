// REQUIRES: tier1, mpi
// DHIR-CATEGORY: Polybench
// C = beta C, then C += alpha A B^T + alpha B A^T: each node scales the rows of C that it then adds to.
// RUN: %run_mpi %s --driver %S/syr2k_driver.c --np 1
// RUN: %run_mpi %s --driver %S/syr2k_driver.c --np 3
// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir 2>/dev/null | FileCheck %s

// CHECK-COUNT-2: "dhir.replicate"
// CHECK-NOT: "dhir.replicate"
module {
  func.func @kernel_syr2k(%arg0: i32, %arg1: i32, %arg2: f32, %arg3: f32, %arg4: memref<?x14xf32>, %arg5: memref<?x9xf32>, %arg6: memref<?x9xf32>)  {
    affine.for %arg7 = 0 to 14 {
      affine.for %arg8 = 0 to 14 {
        %0 = affine.load %arg4[%arg7, %arg8] : memref<?x14xf32>
        %1 = arith.mulf %0, %arg3 : f32
        affine.store %1, %arg4[%arg7, %arg8] : memref<?x14xf32>
      }
    }
    affine.for %arg7 = 0 to 14 {
      affine.for %arg8 = 0 to 14 {
        affine.for %arg9 = 0 to 9 {
          %0 = affine.load %arg5[%arg7, %arg9] : memref<?x9xf32>
          %1 = arith.mulf %arg2, %0 : f32
          %2 = affine.load %arg6[%arg8, %arg9] : memref<?x9xf32>
          %3 = arith.mulf %1, %2 : f32
          %4 = affine.load %arg4[%arg7, %arg8] : memref<?x14xf32>
          %5 = arith.addf %4, %3 : f32
          affine.store %5, %arg4[%arg7, %arg8] : memref<?x14xf32>
          %6 = affine.load %arg6[%arg7, %arg9] : memref<?x9xf32>
          %7 = arith.mulf %arg2, %6 : f32
          %8 = affine.load %arg5[%arg8, %arg9] : memref<?x9xf32>
          %9 = arith.mulf %7, %8 : f32
          %10 = affine.load %arg4[%arg7, %arg8] : memref<?x14xf32>
          %11 = arith.addf %10, %9 : f32
          affine.store %11, %arg4[%arg7, %arg8] : memref<?x14xf32>
        }
      }
    }
    return
  }
}
