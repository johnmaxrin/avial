// REQUIRES: tier1, mpi
// DHIR-CATEGORY: Polybench
// tmp = A x and y = alpha A x + beta B x, in one split loop that writes both.
// RUN: %run_mpi %s --driver %S/gesummv_driver.c --np 1
// RUN: %run_mpi %s --driver %S/gesummv_driver.c --np 3
// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir 2>/dev/null | FileCheck %s

// CHECK-COUNT-1: "dhir.replicate"
// CHECK-NOT: "dhir.replicate"
module {
  func.func @kernel_gesummv(%arg0: i32, %arg1: f32, %arg2: f32, %arg3: memref<?x9xf32>, %arg4: memref<?x9xf32>, %arg5: memref<?xf32>, %arg6: memref<?xf32>, %arg7: memref<?xf32>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %cst = arith.constant 0.000000e+00 : f32
    affine.for %arg8 = 0 to 14 {
      affine.store %cst, %arg5[%arg8] : memref<?xf32>
      affine.store %cst, %arg7[%arg8] : memref<?xf32>
      affine.for %arg9 = 0 to 9 {
        %5 = affine.load %arg3[%arg8, %arg9] : memref<?x9xf32>
        %6 = affine.load %arg6[%arg9] : memref<?xf32>
        %7 = arith.mulf %5, %6 : f32
        %8 = affine.load %arg5[%arg8] : memref<?xf32>
        %9 = arith.addf %7, %8 : f32
        affine.store %9, %arg5[%arg8] : memref<?xf32>
        %10 = affine.load %arg4[%arg8, %arg9] : memref<?x9xf32>
        %11 = affine.load %arg6[%arg9] : memref<?xf32>
        %12 = arith.mulf %10, %11 : f32
        %13 = affine.load %arg7[%arg8] : memref<?xf32>
        %14 = arith.addf %12, %13 : f32
        affine.store %14, %arg7[%arg8] : memref<?xf32>
      }
      %0 = affine.load %arg5[%arg8] : memref<?xf32>
      %1 = arith.mulf %arg1, %0 : f32
      %2 = affine.load %arg7[%arg8] : memref<?xf32>
      %3 = arith.mulf %arg2, %2 : f32
      %4 = arith.addf %1, %3 : f32
      affine.store %4, %arg7[%arg8] : memref<?xf32>
    }
    return
  }
}
