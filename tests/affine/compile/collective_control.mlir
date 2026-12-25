// REQUIRES: tier0
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --affine-to-dhir -o %t.sel
// RUN: FileCheck %s --input-file=%t.sel --implicit-check-not=mpi.allreduce
// RUN: %dhir_opt %t.sel %configs/system_config_2_cpu.json --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --emit-mpi-init | FileCheck %s --check-prefix=MPI
// RUN: sed 's/scf.if %enabled/scf.if %local/' %s > %t.opaque
// RUN: %dhir_opt %t.opaque %configs/system_config_2_cpu.json --affine-to-dhir | FileCheck %s --check-prefix=LOCAL --implicit-check-not=dhir.replicate --implicit-check-not=dhir.all_disjoint

// A vote nested in divergent control cannot establish its own participation.
// An unrelated sibling reached through a common scalar may still distribute.
// CHECK-LABEL: func.func @participation
// CHECK: scf.if
// CHECK-NOT: dhir.
// CHECK: scf.for
// CHECK-NOT: dhir.replicate
// CHECK: scf.if
// CHECK: "dhir.all_disjoint"
// CHECK: scf.if
// CHECK: "dhir.replicate"
// LOCAL: func.func @participation
// MPI-LABEL: func.func @participation
// MPI: mpi.init
// MPI: scf.if
// MPI-NOT: mpi.allreduce
// MPI: scf.for
// MPI: scf.if
// MPI: mpi.allreduce({{.*}}MPI_MIN
// MPI: scf.if
func.func @participation(%a: memref<64xi32>, %b: memref<64xi32>, %enabled: i1) {
  %z = arith.constant 0 : index
  %u = arith.constant 64 : index
  %s = arith.constant 1 : index
  %pa = memref.extract_aligned_pointer_as_index %a : memref<64xi32> -> index
  %pb = memref.extract_aligned_pointer_as_index %b : memref<64xi32> -> index
  %local = arith.cmpi ne, %pa, %pb : index
  scf.if %local {
    scf.for %i = %z to %u step %s {
      %x = memref.load %a[%i] : memref<64xi32>
      memref.store %x, %b[%i] : memref<64xi32>
    }
  } {dhir.rankAgreedGuard}
  scf.if %enabled {
    scf.for %i = %z to %u step %s {
      %x = memref.load %a[%i] : memref<64xi32>
      memref.store %x, %b[%i] : memref<64xi32>
    }
  }
  return
}
