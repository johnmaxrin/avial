// REQUIRES: tier1, mpi
// DHIR-CATEGORY: Polybench
// C = beta C + alpha A A^T, of which only the lower triangle is computed, on f64. The sizes are arguments, so the nodes
// find their rows at run time; the last run gives them shares of different sizes.
// RUN: %run_mpi %s --driver %S/syrk_driver.c --np 1
// RUN: %run_mpi %s --driver %S/syrk_driver.c --np 3
// RUN: %run_mpi %s --driver %S/syrk_driver.c --np 4 --config %config_4_costs
// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir 2>/dev/null | FileCheck %s

// CHECK-COUNT-1: "dhir.replicate"
// CHECK-NOT: "dhir.replicate"
#map = affine_map<(d0) -> (d0 + 1)>
module {
  func.func @kernel_syrk(%arg0: i32, %arg1: i32, %arg2: f64, %arg3: f64, %arg4: memref<?x16xf64>, %arg5: memref<?x9xf64>) {
    %0 = arith.index_cast %arg0 : i32 to index
    %1 = arith.index_cast %arg1 : i32 to index
    affine.for %arg6 = 0 to %0 {
      affine.for %arg7 = 0 to #map(%arg6) {
        %2 = affine.load %arg4[%arg6, %arg7] : memref<?x16xf64>
        %3 = arith.mulf %2, %arg3 : f64
        affine.store %3, %arg4[%arg6, %arg7] : memref<?x16xf64>
      }
      affine.for %arg7 = 0 to %1 {
        affine.for %arg8 = 0 to #map(%arg6) {
          %2 = affine.load %arg5[%arg6, %arg7] : memref<?x9xf64>
          %3 = arith.mulf %arg2, %2 : f64
          %4 = affine.load %arg5[%arg8, %arg7] : memref<?x9xf64>
          %5 = arith.mulf %3, %4 : f64
          %6 = affine.load %arg4[%arg6, %arg8] : memref<?x16xf64>
          %7 = arith.addf %6, %5 : f64
          affine.store %7, %arg4[%arg6, %arg8] : memref<?x16xf64>
        }
      }
    }
    func.return
  }
}
