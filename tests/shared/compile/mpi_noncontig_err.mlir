// REQUIRES: tier0
// DHIR-CATEGORY: negative-check
// An unmarked noncontiguous send requires the standalone pass opt-in.
// RUN: not %dhir_opt %s %config_4_cpu --mpi-impl=mpich --dhir-to-mpi --lower-to-llvm 2>&1 | FileCheck %s

// RUN: %dhir_opt %S/../../manual/mpi_noncontig.mlir --dhir-convert-mpi-to-llvm="strided-point-to-point" | FileCheck %s --check-prefix=STRIDED
// RUN: %dhir_opt %S/../../manual/mpi_contig.mlir --dhir-convert-mpi-to-llvm | FileCheck %s --check-prefix=DENSE
// DENSE: %[[ROWS:.*]] = llvm.extractvalue %{{.*}}[3, 0]
// DENSE: %[[COLS:.*]] = llvm.extractvalue %{{.*}}[3, 1]
// DENSE: %[[TOTAL:.*]] = llvm.mul %[[ROWS]], %[[COLS]]
// DENSE: %[[COUNT:.*]] = llvm.trunc %[[TOTAL]]
// DENSE: llvm.call @MPI_Send(%{{[^,]+}}, %[[COUNT]],
// STRIDED: llvm.call @dhir_comm_strided
// CHECK: error: non-contiguous strided memref is not supported in MPI lowering
func.func @noncontig_send(%buf: memref<4xf32, strided<[2]>>, %dest: i32, %tag: i32) {
  %comm = mpi.comm_world : !mpi.comm
  mpi.send(%buf, %tag, %dest, %comm) : memref<4xf32, strided<[2]>>, i32, i32
  return
}
