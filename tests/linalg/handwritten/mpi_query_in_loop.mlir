// REQUIRES: tier1, mpi
// DHIR-CATEGORY: mpi-lowering
// mpi.comm_rank and mpi.comm_size write their result through a stack slot. The
// MPI lowering runs after scf-to-cf, so a query in a loop sits in a loop block,
// and an alloca there is freed only when the function returns: 3 million
// iterations took at least 24 MB of stack and overflowed the usual 8 MB limit.
// The slots are now freed after each call (stacksave/stackrestore; the IR is
// checked in tests/linalg/compile/mpi_out_param.mlir).
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --skip-mpi-init --lower-to-llvm" %run_mpi %s --driver %S/mpi_query_in_loop_driver.c  --np 2 --config %configs/system_config_2_cpu.json | FileCheck %s
// CHECK: PASS

func.func @sum_queries(%n: index) -> i32 {
  %comm = mpi.comm_world : !mpi.comm
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant 0 : i32
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (i32) {
    %rank = mpi.comm_rank(%comm) : i32
    %size = mpi.comm_size(%comm) : i32
    %t = arith.addi %acc, %rank : i32
    %s = arith.addi %t, %size : i32
    scf.yield %s : i32
  }
  return %r : i32
}
