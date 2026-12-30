// REQUIRES: tier1, mpi
// RUN: env OMP_NUM_THREADS=1 "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/blend_driver.c --np 1 --config %configs/system_config_1_cpu.json
// RUN: env OMP_NUM_THREADS=1 "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/blend_driver.c --np 2 --config %configs/system_config_2_cpu.json
// RUN: env OMP_NUM_THREADS=1 "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/blend_driver.c --np 4 --config %configs/system_config_4_cpu.json
// RUN: env OMP_NUM_THREADS=3 "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm --task-parallel-min-work=0" %run_mpi %s --driver %S/blend_driver.c --np 2 --config %configs/system_config_2_cpu.json
// RUN: env OMP_NUM_THREADS=1 "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm --task-parallel-loops=false" %run_mpi %s --driver %S/blend_driver.c --np 4 --config %configs/system_config_4_cpu_with_costs.json

module {
  func.func @blend(%a: memref<64xi32>, %b: memref<64xi32>, %c: memref<64xi32>) {
    %z = arith.constant 0 : index
    %u = arith.constant 64 : index
    %s = arith.constant 1 : index
    affine.for %i = 0 to 64 {
      %x = affine.load %a[%i] : memref<64xi32>
      affine.store %x, %b[%i] : memref<64xi32>
    }
    scf.for %i = %z to %u step %s {
      %x = memref.load %a[%i] : memref<64xi32>
      memref.store %x, %c[%i] : memref<64xi32>
    }
    return
  }

  func.func @blend_reversed(%a: memref<64xi32>, %b: memref<64xi32>, %c: memref<64xi32>) {
    %z = arith.constant 0 : index
    %u = arith.constant 64 : index
    %s = arith.constant 1 : index
    scf.for %i = %z to %u step %s {
      %x = memref.load %a[%i] : memref<64xi32>
      memref.store %x, %c[%i] : memref<64xi32>
    }
    affine.for %i = 0 to 64 {
      %x = affine.load %a[%i] : memref<64xi32>
      affine.store %x, %b[%i] : memref<64xi32>
    }
    return
  }

  // The affine reader needs a row owned by another rank.
  func.func @blend_dependent(%a: memref<64xi32>, %b: memref<64xi32>, %c: memref<64xi32>) {
    %z = arith.constant 0 : index
    %u = arith.constant 64 : index
    %s = arith.constant 1 : index
    scf.for %i = %z to %u step %s {
      %x = memref.load %a[%i] : memref<64xi32>
      memref.store %x, %c[%i] : memref<64xi32>
    }
    affine.for %i = 0 to 64 {
      %x = affine.load %c[63 - %i] : memref<64xi32>
      affine.store %x, %b[%i] : memref<64xi32>
    }
    return
  }

  // A real SCF recurrence remains ordered after an independent affine split.
  func.func @blend_recurrence(%a: memref<64xi32>, %b: memref<64xi32>, %c: memref<64xi32>) {
    %u = arith.constant 64 : index
    %s = arith.constant 1 : index
    affine.for %i = 0 to 64 {
      %x = affine.load %a[%i] : memref<64xi32>
      affine.store %x, %b[%i] : memref<64xi32>
    }
    scf.for %i = %s to %u step %s {
      %prev = arith.subi %i, %s : index
      %x = memref.load %c[%prev] : memref<64xi32>
      %y = memref.load %b[%i] : memref<64xi32>
      %z = arith.addi %x, %y : i32
      memref.store %z, %c[%i] : memref<64xi32>
    }
    return
  }
}
