// REQUIRES: tier1, mpi
// RUN: env OMP_NUM_THREADS=1 "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/steps_driver.c --np 1 --config %configs/system_config_1_cpu.json
// RUN: env OMP_NUM_THREADS=1 "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/steps_driver.c --np 2 --config %configs/system_config_2_cpu.json
// RUN: env OMP_NUM_THREADS=1 "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/steps_driver.c --np 4 --config %configs/system_config_4_cpu.json
// RUN: env OMP_NUM_THREADS=3 "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm --task-parallel-min-work=0" %run_mpi %s --driver %S/steps_driver.c --np 2 --config %configs/system_config_2_cpu.json
// RUN: env OMP_NUM_THREADS=1 "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm --task-parallel-loops=false" %run_mpi %s --driver %S/steps_driver.c --np 4 --config %configs/system_config_4_cpu_with_costs.json

module {
  func.func @steps(%a: memref<12x8xi32>, %b: memref<12x8xi32>, %c: memref<12x8xi32>) {
    affine.for %i = 0 to 12 step 3 {
      affine.for %j = 0 to 8 {
        %v = affine.load %a[%i, %j] : memref<12x8xi32>
        affine.store %v, %b[%i, %j] : memref<12x8xi32>
      }
    }
    affine.for %j = 0 to 8 {
      affine.for %i = 0 to 12 {
        %v = affine.load %a[%i, %j] : memref<12x8xi32>
        affine.store %v, %c[%i, %j] : memref<12x8xi32>
      }
    }
    return
  }

  // Empty and uneven dynamic shares. The stored value uses the global IV.
  func.func @steps_reversed(%a: memref<12x8xi32>, %b: memref<12x8xi32>, %c: memref<12x8xi32>, %n: index) {
    affine.for %j = 0 to 8 {
      affine.for %i = 0 to 12 {
        %v = affine.load %a[%i, %j] : memref<12x8xi32>
        affine.store %v, %c[%i, %j] : memref<12x8xi32>
      }
    }
    affine.for %i = 0 to %n step 3 {
      affine.for %j = 0 to 8 {
        %v = affine.load %a[%i, %j] : memref<12x8xi32>
        %row = arith.index_cast %i : index to i32
        %w = arith.addi %row, %v : i32
        affine.store %w, %b[%i, %j] : memref<12x8xi32>
      }
    }
    return
  }
}
