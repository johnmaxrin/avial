// REQUIRES: tier1, mpi
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --print-ownership -o /dev/null 2>&1 | FileCheck %s
// RUN: env OMP_NUM_THREADS=1 "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/moving_column_driver.c --np 2 --config %configs/system_config_2_cpu.json
// CHECK: placement=preheader action=refresh fields=1
// CHECK-COUNT-2: placement=inline action=allgather-column

// Rows change owners as the lower bound advances. Each update reads
// the previous version, and the other columns must remain untouched.
func.func @moving_column(%out: memref<?x?xi32>, %n: index, %col: index) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %val = arith.constant 42 : i32
  scf.for %t = %zero to %n step %one {
    scf.for %i = %t to %n step %one {
      %old = memref.load %out[%i, %col] : memref<?x?xi32>
      %next = arith.subi %val, %old : i32
      memref.store %next, %out[%i, %col] : memref<?x?xi32>
    }
  }
  return
}
