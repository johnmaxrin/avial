// REQUIRES: tier1, mpi
// DHIR-CATEGORY: mpi-lowering
// Runs the communication ops (send/recv, allreduce with every legal reduction,
// allgather, reduce_scatter_block, barrier) against the installed MPI library, with
// element types the lowering moves as same-size integers (i1, f16, index). The
// handles the lowering emits (Open MPI symbols, MPICH constants) are only checked
// for real when linked and run.
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --skip-mpi-init --lower-to-llvm" %run_mpi %s --driver %S/mpi_collectives_driver.c --np 4 --config %config_4_cpu

func.func @mpi_collectives(%fin: memref<8xf32>, %fout: memref<8xf32>, %imax: memref<8xi32>,
                           %flags: memref<8xi1>, %part: memref<2xf32>, %all: memref<8xf32>,
                           %hsend: memref<4xf16>, %hrecv: memref<4xf16>,
                           %xsend: memref<4xindex>, %xrecv: memref<4xindex>,
                           %ops_in: memref<4xi32>, %omin: memref<4xi32>, %oprod: memref<4xi32>,
                           %oland: memref<4xi32>, %oband: memref<4xi32>, %obor: memref<4xi32>,
                           %olxor: memref<4xi32>, %obxor: memref<4xi32>) {
  %comm = mpi.comm_world : !mpi.comm
  %rank = mpi.comm_rank(%comm) : i32
  %size = mpi.comm_size(%comm) : i32

  mpi.allreduce(%fin, %fout, MPI_SUM, %comm) : memref<8xf32>, memref<8xf32>
  mpi.allreduce(%imax, %imax, MPI_MAX, %comm) : memref<8xi32>, memref<8xi32>
  mpi.allreduce(%flags, %flags, MPI_LOR, %comm) : memref<8xi1>, memref<8xi1>
  mpi.allgather(%part, %all, %comm) : memref<2xf32>, memref<8xf32>
  mpi.reduce_scatter_block(%fin, %part, MPI_SUM, %comm) : memref<8xf32>, memref<2xf32>

  mpi.allreduce(%ops_in, %omin, MPI_MIN, %comm) : memref<4xi32>, memref<4xi32>
  mpi.allreduce(%ops_in, %oprod, MPI_PROD, %comm) : memref<4xi32>, memref<4xi32>
  mpi.allreduce(%ops_in, %oland, MPI_LAND, %comm) : memref<4xi32>, memref<4xi32>
  mpi.allreduce(%ops_in, %oband, MPI_BAND, %comm) : memref<4xi32>, memref<4xi32>
  mpi.allreduce(%ops_in, %obor, MPI_BOR, %comm) : memref<4xi32>, memref<4xi32>
  mpi.allreduce(%ops_in, %olxor, MPI_LXOR, %comm) : memref<4xi32>, memref<4xi32>
  mpi.allreduce(%ops_in, %obxor, MPI_BXOR, %comm) : memref<4xi32>, memref<4xi32>

  // Ring exchange; even ranks send first so the blocking calls cannot deadlock.
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %tag = arith.constant 7 : i32
  %r1 = arith.addi %rank, %c1 : i32
  %next = arith.remsi %r1, %size : i32
  %r2 = arith.addi %rank, %size : i32
  %r3 = arith.subi %r2, %c1 : i32
  %prev = arith.remsi %r3, %size : i32
  %parity = arith.remsi %rank, %c2 : i32
  %even = arith.cmpi eq, %parity, %c0 : i32
  scf.if %even {
    mpi.send(%hsend, %tag, %next, %comm) : memref<4xf16>, i32, i32
    mpi.send(%xsend, %tag, %next, %comm) : memref<4xindex>, i32, i32
    mpi.recv(%hrecv, %tag, %prev, %comm) : memref<4xf16>, i32, i32
    mpi.recv(%xrecv, %tag, %prev, %comm) : memref<4xindex>, i32, i32
  } else {
    mpi.recv(%hrecv, %tag, %prev, %comm) : memref<4xf16>, i32, i32
    mpi.recv(%xrecv, %tag, %prev, %comm) : memref<4xindex>, i32, i32
    mpi.send(%hsend, %tag, %next, %comm) : memref<4xf16>, i32, i32
    mpi.send(%xsend, %tag, %next, %comm) : memref<4xindex>, i32, i32
  }
  mpi.barrier(%comm)
  return
}
