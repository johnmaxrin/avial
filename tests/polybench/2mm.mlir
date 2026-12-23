// REQUIRES: tier1, mpi
// DHIR-CATEGORY: Polybench
// tmp = alpha A B, then D = beta D + tmp C. Each product writes its result by rows, so both are split; the second reads
// only the rows of tmp that its own node wrote.
// RUN: %run_mpi %s --driver %S/2mm_driver.c --np 1
// RUN: %run_mpi %s --driver %S/2mm_driver.c --np 3
// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir 2>/dev/null | FileCheck %s

// CHECK-COUNT-2: "dhir.replicate"
// CHECK-NOT: "dhir.replicate"
module {
  func.func @kernel_2mm(%arg0: i32, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: f32, %arg5: f32, %arg6: memref<?x9xf32>, %arg7: memref<?x7xf32>, %arg8: memref<?x9xf32>, %arg9: memref<?x11xf32>, %arg10: memref<?x11xf32>)  {
    %cst = arith.constant 0.000000e+00 : f32
    affine.for %arg11 = 0 to 13 {
      affine.for %arg12 = 0 to 9 {
        affine.store %cst, %arg6[%arg11, %arg12] : memref<?x9xf32>
        affine.for %arg13 = 0 to 7 {
          %0 = affine.load %arg7[%arg11, %arg13] : memref<?x7xf32>
          %1 = arith.mulf %arg4, %0 : f32
          %2 = affine.load %arg8[%arg13, %arg12] : memref<?x9xf32>
          %3 = arith.mulf %1, %2 : f32
          %4 = affine.load %arg6[%arg11, %arg12] : memref<?x9xf32>
          %5 = arith.addf %4, %3 : f32
          affine.store %5, %arg6[%arg11, %arg12] : memref<?x9xf32>
        }
      }
    }
    affine.for %arg11 = 0 to 13 {
      affine.for %arg12 = 0 to 11 {
        %0 = affine.load %arg10[%arg11, %arg12] : memref<?x11xf32>
        %1 = arith.mulf %0, %arg5 : f32
        affine.store %1, %arg10[%arg11, %arg12] : memref<?x11xf32>
        affine.for %arg13 = 0 to 9 {
          %2 = affine.load %arg6[%arg11, %arg13] : memref<?x9xf32>
          %3 = affine.load %arg9[%arg13, %arg12] : memref<?x11xf32>
          %4 = arith.mulf %2, %3 : f32
          %5 = affine.load %arg10[%arg11, %arg12] : memref<?x11xf32>
          %6 = arith.addf %5, %4 : f32
          affine.store %6, %arg10[%arg11, %arg12] : memref<?x11xf32>
        }
      }
    }
    return
  }
}
