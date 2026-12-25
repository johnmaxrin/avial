// REQUIRES: tier1, mpi
// DHIR-CATEGORY: mpi-lowering
// Collectives check buffer lengths against the communicator size when the program runs: allgather and
// reduce_scatter_block always (the process count is unknown when compiling), allreduce when a shape is dynamic.
// Matching lengths pass. Each mismatch case, enabled by stripping its marker, passes the compile-time checks
// (the lengths are multiples) and must abort with the check's message.
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --skip-mpi-init --lower-to-llvm" %run_mpi %s --driver %S/mpi_count_check_driver.c --np 4
// RUN: sed 's|//AR//||' %s > %t.ar.mlir
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --skip-mpi-init --lower-to-llvm" %run_mpi %t.ar.mlir --driver %S/mpi_count_check_driver.c --np 4 --expect-fail 2>&1 | FileCheck %s --check-prefix=AR
// RUN: sed 's|//AG//||' %s > %t.ag.mlir
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --skip-mpi-init --lower-to-llvm" %run_mpi %t.ag.mlir --driver %S/mpi_count_check_driver.c --np 4 --expect-fail 2>&1 | FileCheck %s --check-prefix=AG
// RUN: sed 's|//RSB//||' %s > %t.rsb.mlir
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --skip-mpi-init --lower-to-llvm" %run_mpi %t.rsb.mlir --driver %S/mpi_count_check_driver.c --np 4 --expect-fail 2>&1 | FileCheck %s --check-prefix=RSB

// AR: error: mpi.allreduce receive buffer must have as many elements as the send buffer: 2 elements, expected 4
// AG: error: mpi.allgather receive buffer must hold one send buffer per process: 4 elements, expected 8
// RSB: error: mpi.reduce_scatter_block send buffer must hold one receive buffer per process: 4 elements, expected 8

// The driver passes %dyn_a and %dyn_b with 4 elements and %dyn_short with 2.
func.func @count_check(%dyn_a: memref<?xf32>, %dyn_b: memref<?xf32>, %dyn_short: memref<?xf32>,
                       %two: memref<2xf32>, %four: memref<4xf32>, %eight: memref<8xf32>) {
  %comm = mpi.comm_world : !mpi.comm
  mpi.allreduce(%dyn_a, %dyn_b, MPI_SUM, %comm) : memref<?xf32>, memref<?xf32>
  mpi.allgather(%two, %eight, %comm) : memref<2xf32>, memref<8xf32>
  mpi.reduce_scatter_block(%eight, %two, MPI_SUM, %comm) : memref<8xf32>, memref<2xf32>
  //AR// mpi.allreduce(%dyn_a, %dyn_short, MPI_SUM, %comm) : memref<?xf32>, memref<?xf32>
  //AG// mpi.allgather(%two, %four, %comm) : memref<2xf32>, memref<4xf32>
  //RSB// mpi.reduce_scatter_block(%four, %two, MPI_SUM, %comm) : memref<4xf32>, memref<2xf32>
  return
}
