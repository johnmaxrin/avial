// REQUIRES: tier1, mpi
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --affine-to-dhir --distribute-min-work=0 | FileCheck %s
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

  // Both fissioned recurrences stay serial. Only %c becomes a task, but
  // reordering the updates to %a and %b still requires their own check.
  // CHECK-LABEL: func.func @serial_fission(
  // CHECK: "dhir.if_disjoint"(%arg0, %arg1, %arg0, %arg2, %arg1, %arg2)
  // CHECK: scf.for
  // CHECK: memref.store {{.*}}, %arg0[
  // CHECK: scf.for
  // CHECK: memref.store {{.*}}, %arg1[
  // CHECK: "dhir.replicate"(%arg2)
  // CHECK: }, {
  // CHECK: scf.for
  // CHECK: memref.store {{.*}}, %arg0[
  // CHECK-NOT: scf.for
  // CHECK: memref.store {{.*}}, %arg1[
  func.func @serial_fission(%a: memref<1xi32>, %b: memref<1xi32>, %c: memref<8xi32>) {
    %one = arith.constant 1 : i32
    %two = arith.constant 2 : i32
    affine.for %i = 0 to 3 {
      %x = affine.load %a[0] : memref<1xi32>
      %inc = arith.addi %x, %one : i32
      affine.store %inc, %a[0] : memref<1xi32>
      %y = affine.load %b[0] : memref<1xi32>
      %dbl = arith.muli %y, %two : i32
      affine.store %dbl, %b[0] : memref<1xi32>
    }
    affine.for %i = 0 to 8 {
      %idx = arith.index_cast %i : index to i32
      affine.store %idx, %c[%i] : memref<8xi32>
    }
    return
  }
}
