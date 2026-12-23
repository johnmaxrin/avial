// REQUIRES: tier1, mpi
// DHIR-CATEGORY: parallel-outer + reduction-inner, 2-D gather
// The kernel of polybench/gemm.mlir on 1 to 4 ranks, 13x7 * 7x11: the 13 rows do not divide by 2, 3 or 4 ranks, and
// each rank sends whole rows of the result (a message of only the row count would pass for a 1-D result).
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/gemm_driver.c --np 1 --config %configs/system_config_1_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/gemm_driver.c --np 2 --config %configs/system_config_2_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/gemm_driver.c --np 3 --config %configs/system_config_3_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/gemm_driver.c --np 4 --config %configs/system_config_4_cpu.json

module  {
  func.func @matmul(%arg0: i32, %arg1: i32, %arg2: i32, %arg3: memref<?x7xf32>, %arg4: memref<?x11xf32>, %arg5: memref<?x11xf32>) {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = arith.index_cast %arg0 : i32 to index
    %1 = arith.index_cast %arg1 : i32 to index
    %2 = arith.index_cast %arg2 : i32 to index
    affine.for %arg6 = 0 to 13 {
      affine.for %arg7 = 0 to 11 {
        affine.store %cst, %arg5[%arg6, %arg7] : memref<?x11xf32>
        affine.for %arg8 = 0 to 7 {
          %3 = affine.load %arg3[%arg6, %arg8] : memref<?x7xf32>
          %4 = affine.load %arg4[%arg8, %arg7] : memref<?x11xf32>
          %5 = arith.mulf %3, %4 : f32
          %6 = affine.load %arg5[%arg6, %arg7] : memref<?x11xf32>
          %7 = arith.addf %6, %5 : f32
          affine.store %7, %arg5[%arg6, %arg7] : memref<?x11xf32>
        }
      }
    }
    return
  }
}
