// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// --mpi-impl keeps other DLTI entries; --lower-to-llvm strips it (MPICH when omitted).
// RUN: %dhir_opt %s %config_4_cpu --mpi-impl=openmpi --std-to-dhir --linalg-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=KEEP_DLTI
// RUN: %dhir_opt %s %config_4_cpu --mpi-impl=openmpi --std-to-dhir --linalg-to-dhir --dhir-to-mpi --skip-mpi-init --lower-to-llvm | FileCheck %s --check-prefix=OPENMPI
// RUN: %dhir_opt %s %config_4_cpu --mpi-impl=mpich --std-to-dhir --linalg-to-dhir --dhir-to-mpi --skip-mpi-init --lower-to-llvm | FileCheck %s --check-prefix=MPICH
// RUN: %dhir_opt %s %config_4_cpu --std-to-dhir --linalg-to-dhir --dhir-to-mpi --skip-mpi-init --lower-to-llvm 2> %t.stderr | FileCheck %s --check-prefix=DEFAULT
// RUN: FileCheck %s --check-prefix=WARN --input-file=%t.stderr --implicit-check-not="see current operation"
// dhir-attach-topology without mpi-impl keeps the entry the module has.
// RUN: %dhir_opt %s --dhir-attach-topology="config=%config_4_cpu mpi-impl=openmpi" --dhir-attach-topology=config=%config_4_cpu | FileCheck %s --check-prefix=KEEP_IMPL
// KEEP_IMPL: "MPI:Implementation" = "OpenMPI"

// KEEP_DLTI: module attributes
// KEEP_DLTI-SAME: dhir.target_devices =
// KEEP_DLTI-SAME: "test.key" = 42 : i32
// KEEP_DLTI-SAME: "MPI:Implementation" = "OpenMPI"

// OPENMPI: module attributes
// OPENMPI-SAME: dhir.target_devices =
// OPENMPI-SAME: "test.key" = 42 : i32
// OPENMPI-NOT: MPI:Implementation
// OPENMPI: @ompi_mpi_comm_world

// MPICH: module attributes
// MPICH-SAME: dhir.target_devices =
// MPICH-SAME: "test.key" = 42 : i32
// MPICH-NOT: MPI:Implementation
// MPICH: 1140850688

// WARN: warning: no "MPI:Implementation" in DLTI, defaulting to MPICH

// DEFAULT: module attributes
// DEFAULT-SAME: dhir.target_devices =
// DEFAULT-SAME: "test.key" = 42 : i32
// DEFAULT: 1140850688

module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<"test.key", 42 : i32>>} {
  func.func @mpi_abi(%a: memref<4xf32>, %b: memref<4xf32>) {
    linalg.add ins(%a, %a : memref<4xf32>, memref<4xf32>) outs(%b : memref<4xf32>)
    return
  }
}
