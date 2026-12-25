// REQUIRES: tier1, mpi
// DHIR-CATEGORY: a 1-D input indexed by the inner loop
// The inner loop indexes %x, so every node needs all of it.
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/matvec_driver.c --np 1 --config %configs/system_config_1_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/matvec_driver.c --np 2 --config %configs/system_config_2_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/matvec_driver.c --np 3 --config %configs/system_config_3_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/matvec_driver.c --np 4 --config %configs/system_config_4_cpu.json

func.func @matvec(%a: memref<?x11xf32>, %x: memref<?xf32>, %y: memref<?xf32>) {
  affine.for %i = 0 to 13 {
    affine.for %j = 0 to 11 {
      %0 = affine.load %a[%i, %j] : memref<?x11xf32>
      %1 = affine.load %x[%j] : memref<?xf32>
      %2 = affine.load %y[%i] : memref<?xf32>
      %3 = arith.mulf %0, %1 : f32
      %4 = arith.addf %2, %3 : f32
      affine.store %4, %y[%i] : memref<?xf32>
    }
  }
  return
}
