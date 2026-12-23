// REQUIRES: tier1, mpi
// DHIR-CATEGORY: Polybench
// C = A + B.
// RUN: %run_mpi %s --driver %S/add2d_driver.c --np 1
// RUN: %run_mpi %s --driver %S/add2d_driver.c --np 3
// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir 2>/dev/null | FileCheck %s

// CHECK-COUNT-1: "dhir.replicate"
// CHECK-NOT: "dhir.replicate"
module {
  func.func @matadd(%arg0: i32, %arg1: i32, %arg2: memref<?x9xf32>, %arg3: memref<?x9xf32>, %arg4: memref<?x9xf32>) {
    %0 = arith.index_cast %arg0 : i32 to index
    %1 = arith.index_cast %arg1 : i32 to index

    affine.for %arg5 = 0 to 13 {
      affine.for %arg6 = 0 to 9 {
        %2 = affine.load %arg2[%arg5, %arg6] : memref<?x9xf32>
        %3 = affine.load %arg3[%arg5, %arg6] : memref<?x9xf32>
        %4 = arith.addf %2, %3 : f32
        affine.store %4, %arg4[%arg5, %arg6] : memref<?x9xf32>
      }
    }
    return
  }
}
