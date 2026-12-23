// REQUIRES: tier1, mpi
// DHIR-CATEGORY: stencil, neighbour reads across task boundaries
// The kernel of polybench/jacobi.mlir on 1 to 4 ranks: 65 interior points, which do not divide by 2, 3 or 4
// ranks, and every time step reads values that another rank computed in the step before.
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/jacobi_driver.c --np 1 --config %configs/system_config_1_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/jacobi_driver.c --np 2 --config %configs/system_config_2_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/jacobi_driver.c --np 3 --config %configs/system_config_3_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/jacobi_driver.c --np 4 --config %configs/system_config_4_cpu.json

module {
  func.func @kernel_jacobi(%arg0: i32, %arg1: i32, %arg2: memref<?xf32>, %arg3: memref<?xf32>) {
    %c-1_i32 = arith.constant -1 : i32
    %cst = arith.constant 3.333300e-01 : f64
    %c1_i32 = arith.constant 1 : i32
    affine.for %arg4 = 0 to 20 {
      affine.for %arg5 = 1 to 66 {
        %0 = arith.index_cast %arg5 : index to i32
        %1 = arith.addi %0, %c-1_i32 : i32
        %2 = arith.index_cast %1 : i32 to index
        %3 = affine.load %arg2[%arg5 - 1] : memref<?xf32>
        %4 = affine.load %arg2[%arg5] : memref<?xf32>
        %5 = arith.addf %3, %4 : f32
        %6 = arith.addi %0, %c1_i32 : i32
        %7 = arith.index_cast %6 : i32 to index
        %8 = affine.load %arg2[%arg5 + 1] : memref<?xf32>
        %9 = arith.addf %5, %8 : f32
        %10 = arith.extf %9 : f32 to f64
        %11 = arith.mulf %10, %cst : f64
        %12 = arith.truncf %11 : f64 to f32
        affine.store %12, %arg3[%arg5] : memref<?xf32>
      }
      affine.for %arg5 = 1 to 66 {
        %0 = affine.load %arg3[%arg5] : memref<?xf32>
        affine.store %0, %arg2[%arg5] : memref<?xf32>
      }
    }
    return
  }
}
