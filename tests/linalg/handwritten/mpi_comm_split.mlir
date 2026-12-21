// REQUIRES: tier1, mpi
// DHIR-CATEGORY: mpi-lowering
// mpi.comm_split returns a communicator of the MPI library's own type: a pointer
// for Open MPI, an int for MPICH. The lowering must load it at that width; an
// Open MPI program whose communicator was read as an i32 and sign-extended
// crashed at its first use (here mpi.comm_rank). The driver splits 4 ranks by
// parity, in reverse rank order, and checks the new ranks and an allreduce over
// the new communicator.
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --skip-mpi-init --lower-to-llvm" %run_mpi %s --driver %S/mpi_comm_split_driver.c  --np 4 --config %config_4_cpu | FileCheck %s
// CHECK: PASS

func.func @split_rank(%color: i32, %key: i32, %in: memref<1xi32>, %out: memref<1xi32>) -> i32 {
  %world = mpi.comm_world : !mpi.comm
  %new = mpi.comm_split(%world, %color, %key) : !mpi.comm
  %rank = mpi.comm_rank(%new) : i32
  mpi.allreduce(%in, %out, MPI_SUM, %new) : memref<1xi32>, memref<1xi32>
  return %rank : i32
}
