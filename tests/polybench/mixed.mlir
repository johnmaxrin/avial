// REQUIRES: tier1, mpi
// DHIR-CATEGORY: Polybench
// The kernels of gemm, 2mm and add2d in one function, on arrays of their own: all their loops are split, and only the
// second product of 2mm has to wait for another loop.
// RUN: %run_mpi %s --driver %S/mixed_driver.c --np 1
// RUN: %run_mpi %s --driver %S/mixed_driver.c --np 3
// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir 2>/dev/null | FileCheck %s

// CHECK-COUNT-4: "dhir.replicate"
// CHECK-NOT: "dhir.replicate"
module {
  func.func @kernel_mixed(%alpha: f32, %beta: f32, %gemm_a: memref<?x11xf32>, %gemm_b: memref<?x7xf32>, %gemm_c: memref<?x7xf32>, %tmp: memref<?x9xf32>, %a: memref<?x7xf32>, %b: memref<?x9xf32>, %c: memref<?x11xf32>, %d: memref<?x11xf32>, %add_a: memref<?x5xf32>, %add_b: memref<?x5xf32>, %add_c: memref<?x5xf32>) {
    %cst = arith.constant 0.000000e+00 : f32
    affine.for %i = 0 to 13 {
      affine.for %j = 0 to 7 {
        affine.store %cst, %gemm_c[%i, %j] : memref<?x7xf32>
        affine.for %k = 0 to 11 {
          %0 = affine.load %gemm_a[%i, %k] : memref<?x11xf32>
          %1 = affine.load %gemm_b[%k, %j] : memref<?x7xf32>
          %2 = arith.mulf %0, %1 : f32
          %3 = affine.load %gemm_c[%i, %j] : memref<?x7xf32>
          %4 = arith.addf %3, %2 : f32
          affine.store %4, %gemm_c[%i, %j] : memref<?x7xf32>
        }
      }
    }
    affine.for %i = 0 to 13 {
      affine.for %j = 0 to 9 {
        affine.store %cst, %tmp[%i, %j] : memref<?x9xf32>
        affine.for %k = 0 to 7 {
          %0 = affine.load %a[%i, %k] : memref<?x7xf32>
          %1 = arith.mulf %alpha, %0 : f32
          %2 = affine.load %b[%k, %j] : memref<?x9xf32>
          %3 = arith.mulf %1, %2 : f32
          %4 = affine.load %tmp[%i, %j] : memref<?x9xf32>
          %5 = arith.addf %4, %3 : f32
          affine.store %5, %tmp[%i, %j] : memref<?x9xf32>
        }
      }
    }
    affine.for %i = 0 to 13 {
      affine.for %j = 0 to 11 {
        %0 = affine.load %d[%i, %j] : memref<?x11xf32>
        %1 = arith.mulf %0, %beta : f32
        affine.store %1, %d[%i, %j] : memref<?x11xf32>
        affine.for %k = 0 to 9 {
          %2 = affine.load %tmp[%i, %k] : memref<?x9xf32>
          %3 = affine.load %c[%k, %j] : memref<?x11xf32>
          %4 = arith.mulf %2, %3 : f32
          %5 = affine.load %d[%i, %j] : memref<?x11xf32>
          %6 = arith.addf %5, %4 : f32
          affine.store %6, %d[%i, %j] : memref<?x11xf32>
        }
      }
    }
    affine.for %i = 0 to 10 {
      affine.for %j = 0 to 5 {
        %0 = affine.load %add_a[%i, %j] : memref<?x5xf32>
        %1 = affine.load %add_b[%i, %j] : memref<?x5xf32>
        %2 = arith.addf %0, %1 : f32
        affine.store %2, %add_c[%i, %j] : memref<?x5xf32>
      }
    }
    return
  }
}
