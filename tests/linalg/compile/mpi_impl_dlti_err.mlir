// REQUIRES: tier0
// DHIR-CATEGORY: mpi-lowering
// The MPI lowering needs the module's "MPI:Implementation" DLTI entry to be
// "OpenMPI" or "MPICH": handles of the wrong ABI crash at the first MPI call,
// so a missing or unknown entry is an error, not a fallback to MPICH. The error
// about the implementation is reported once per module, at the module, without
// printing the module; partial conversion then reports the first MPI op it
// could not convert.
// RUN: not %dhir_opt %s --split-input-file --dhir-convert-mpi-to-llvm 2>&1 | FileCheck %s --implicit-check-not=func.func --implicit-check-not=llvm.mlir.constant --implicit-check-not=warning:

// CHECK: :[[@LINE+3]]:1: error: unknown "MPI:Implementation" value in DLTI ("openmpi"): expected "OpenMPI" or "MPICH"
// CHECK: :[[@LINE+4]]:13: error: failed to legalize operation 'mpi.comm_world'
// CHECK-NOT: "MPI:Implementation" value
module attributes {dlti.dl_spec = #dlti.dl_spec<"MPI:Implementation" = "openmpi">} {
  func.func @lowercase() -> i32 {
    %comm = mpi.comm_world : !mpi.comm
    %rank = mpi.comm_rank(%comm) : i32
    mpi.barrier(%comm)
    return %rank : i32
  }
}

// -----

// CHECK: :[[@LINE+3]]:1: error: unknown "MPI:Implementation" value in DLTI (42 : i64): expected "OpenMPI" or "MPICH"
// CHECK: :[[@LINE+4]]:13: error: failed to legalize operation 'mpi.comm_world'
// CHECK-NOT: "MPI:Implementation" value
module attributes {dlti.dl_spec = #dlti.dl_spec<"MPI:Implementation" = 42>} {
  func.func @not_a_string() {
    %comm = mpi.comm_world : !mpi.comm
    mpi.barrier(%comm)
    mpi.barrier(%comm)
    return
  }
}

// -----

// CHECK: :[[@LINE+3]]:1: error: the module has MPI ops but no "MPI:Implementation" in DLTI to say which MPI to lower them for: set it to "OpenMPI" or "MPICH" (dhir-attach-topology's mpi-impl=openmpi|mpich, or --mpi-impl=openmpi|mpich with the original interface)
// CHECK: :[[@LINE+4]]:13: error: failed to legalize operation 'mpi.comm_world'
// CHECK-NOT: "MPI:Implementation" in DLTI
module {
  func.func @missing() {
    %comm = mpi.comm_world : !mpi.comm
    mpi.barrier(%comm)
    mpi.barrier(%comm)
    return
  }
}
