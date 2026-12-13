// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// dhir-strip-mpi-dlti refuses to drop the MPI implementation while MPI ops that
// the MPI lowering would read it for are left.

// RUN: not %dhir_opt %s --dhir-strip-mpi-dlti 2>&1 | FileCheck %s --check-prefix=ERR
// RUN: %dhir_opt %s --dhir-convert-mpi-to-llvm --dhir-strip-mpi-dlti | FileCheck %s

// ERR: error: 'mpi.comm_world' is not lowered yet: run dhir-convert-mpi-to-llvm, which reads "MPI:Implementation", before dhir-strip-mpi-dlti

// CHECK: module attributes {dlti.dl_spec = #dlti.dl_spec<"test.key" = 42 : i32>}
// CHECK: @ompi_mpi_comm_world
module attributes {dlti.dl_spec = #dlti.dl_spec<"test.key" = 42 : i32, "MPI:Implementation" = "OpenMPI">} {
  func.func @f() -> !mpi.comm {
    %0 = mpi.comm_world : !mpi.comm
    return %0 : !mpi.comm
  }
}
