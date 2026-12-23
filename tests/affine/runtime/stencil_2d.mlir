// REQUIRES: tier1, mpi
// DHIR-CATEGORY: stencil, neighbour reads across task boundaries
// One sweep of a 2-D stencil: a node needs the rows of %a next to its own.
// The outer loop is split: its iterations read the same elements of %a, but two reads are no dependence.
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/stencil_2d_driver.c --np 1 --config %configs/system_config_1_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/stencil_2d_driver.c --np 2 --config %configs/system_config_2_cpu.json
// With the default threshold, the tasks' loops are too small for threads.
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/stencil_2d_driver.c --np 2 --config %configs/system_config_2_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/stencil_2d_driver.c --np 3 --config %configs/system_config_3_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/stencil_2d_driver.c --np 4 --config %configs/system_config_4_cpu.json

func.func @stencil_2d(%a: memref<?x11xf32>, %b: memref<?x11xf32>) {
  affine.for %i = 1 to 12 {
    affine.for %j = 1 to 10 {
      %0 = affine.load %a[%i - 1, %j] : memref<?x11xf32>
      %1 = affine.load %a[%i + 1, %j] : memref<?x11xf32>
      %2 = affine.load %a[%i, %j - 1] : memref<?x11xf32>
      %3 = affine.load %a[%i, %j + 1] : memref<?x11xf32>
      %4 = arith.addf %0, %1 : f32
      %5 = arith.addf %2, %3 : f32
      %6 = arith.addf %4, %5 : f32
      affine.store %6, %b[%i, %j] : memref<?x11xf32>
    }
  }
  return
}
