// REQUIRES: tier1, mpi
// DHIR-CATEGORY: input read by columns
// Each node writes rows of %b from columns of %a, so it needs all of %a.
// The loop's index picks a column of %a as well as a row of %b, so it must be the index of the whole loop on every node.
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/transpose_driver.c --np 1 --config %configs/system_config_1_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/transpose_driver.c --np 2 --config %configs/system_config_2_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/transpose_driver.c --np 3 --config %configs/system_config_3_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/transpose_driver.c --np 4 --config %configs/system_config_4_cpu.json

func.func @transpose(%a: memref<?x13xf32>, %b: memref<?x11xf32>) {
  affine.for %i = 0 to 13 {
    affine.for %j = 0 to 11 {
      %0 = affine.load %a[%j, %i] : memref<?x13xf32>
      affine.store %0, %b[%i, %j] : memref<?x11xf32>
    }
  }
  return
}
