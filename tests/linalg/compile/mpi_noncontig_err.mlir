// REQUIRES: tier0
// DHIR-CATEGORY: negative-check
// MPI lowering must reject statically non-contiguous strided memrefs rather than silently flattening element counts.
// RUN: not %dhir_opt %s %config_4_cpu --dhir-to-mpi --lower-to-llvm 2>&1 | FileCheck %s

// CHECK: error: non-contiguous strided memref is not supported in MPI lowering
func.func @noncontig_send(%buf: memref<4xf32, strided<[2]>>, %dest: i32, %tag: i32) {
  %comm = mpi.comm_world : !mpi.comm
  mpi.send(%buf, %tag, %dest, %comm) : memref<4xf32, strided<[2]>>, i32, i32
  return
}
