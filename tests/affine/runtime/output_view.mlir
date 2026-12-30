// REQUIRES: tier1, mpi
// The row-only copy is a control for the same row beside a column shard.
// RUN: env OMP_NUM_THREADS=1 "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm" timeout 60 %run_mpi %s --driver %S/output_view_driver.c --np 1 --config %configs/system_config_1_cpu.json
// RUN: env OMP_NUM_THREADS=1 "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm" timeout 60 %run_mpi %s --driver %S/output_view_driver.c --np 2 --config %configs/system_config_2_cpu.json
// RUN: env OMP_NUM_THREADS=1 "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm" timeout 60 %run_mpi %s --driver %S/output_view_driver.c --np 4 --config %configs/system_config_4_cpu.json
// RUN: env OMP_NUM_THREADS=3 "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm" timeout 60 %run_mpi %s --driver %S/output_view_driver.c --np 2 --config %configs/system_config_2_cpu.json

module {
  func.func @view(%a: memref<8xi32>, %b: memref<12xi32>, %c: memref<2x8xi32>) {
    %sub = memref.subview %b[2] [8] [1] : memref<12xi32> to memref<8xi32, strided<[1], offset: 2>>
    affine.for %i = 0 to 8 {
      %v = affine.load %a[%i] : memref<8xi32>
      affine.store %v, %sub[%i] : memref<8xi32, strided<[1], offset: 2>>
    }
    affine.for %j = 0 to 8 {
      %v = affine.load %a[%j] : memref<8xi32>
      affine.store %v, %c[0, %j] : memref<2x8xi32>
    }
    return
  }

  func.func @row_only(%a: memref<8xi32>, %b: memref<12xi32>) {
    %sub = memref.subview %b[2] [8] [1] : memref<12xi32> to memref<8xi32, strided<[1], offset: 2>>
    affine.for %i = 0 to 8 {
      %v = affine.load %a[%i] : memref<8xi32>
      affine.store %v, %sub[%i] : memref<8xi32, strided<[1], offset: 2>>
    }
    return
  }
}
