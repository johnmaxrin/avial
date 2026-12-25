// REQUIRES: tier1, mpi
// Aliasing can change the producer of a row even when each loop uses a single
// subscript. Exercise both sides of a cut and a loop-carried dependence.
// RUN: env OMP_NUM_THREADS=1 "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/argument_alias_driver.c --np 1 --config %configs/system_config_1_cpu.json
// RUN: env OMP_NUM_THREADS=1 "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/argument_alias_driver.c --np 2 --config %configs/system_config_2_cpu.json
// RUN: env OMP_NUM_THREADS=1 "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/argument_alias_driver.c --np 4 --config %configs/system_config_4_cpu.json
module {
  func.func @adjacent(%a: memref<8xi32>, %b: memref<8xi32>) {
    %c42 = arith.constant 42 : i32
    affine.for %i = 0 to 8 {
      affine.store %c42, %a[%i] : memref<8xi32>
    }
    affine.for %i = 2 to 8 {
      %v = affine.load %b[%i] : memref<8xi32>
      %w = arith.addi %v, %c42 : i32
      affine.store %w, %b[%i] : memref<8xi32>
    }
    return
  }

  // The unrelated store separates the tasks. At two ranks, the consumer
  // needs element 3 on rank 1, but the producer wrote it on rank 0.
  func.func @separated(%a: memref<8xi32>, %b: memref<8xi32>) {
    %c0 = arith.constant 0 : index
    %c42 = arith.constant 42 : i32
    affine.for %i = 0 to 8 {
      affine.store %c42, %a[%i] : memref<8xi32>
    }
    %tmp = memref.alloc() : memref<1xi32>
    memref.store %c42, %tmp[%c0] : memref<1xi32>
    affine.for %i = 0 to 6 {
      %v = affine.load %b[%i] : memref<8xi32>
      %w = arith.addi %v, %c42 : i32
      affine.store %w, %b[%i] : memref<8xi32>
    }
    memref.dealloc %tmp : memref<1xi32>
    return
  }

  func.func @shifted(%a: memref<8xi32>, %b: memref<8xi32>) {
    %c1 = arith.constant 1 : i32
    affine.for %i = 0 to 8 {
      %v = affine.load %a[%i] : memref<8xi32>
      %w = arith.addi %v, %c1 : i32
      affine.store %w, %b[%i] : memref<8xi32>
    }
    return
  }
}
