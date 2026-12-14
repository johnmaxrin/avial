// REQUIRES: tier0
// DHIR-CATEGORY: negative-check
// MPI lowering reports element types, reductions and buffer pairs it cannot lower
// with a diagnostic, instead of asserting or emitting a call that misbehaves at run time.
// Each case is enabled by stripping its marker, because conversion stops at the first failure.
// RUN: sed 's|//TYPE//||' %s | not %dhir_opt /dev/stdin %config_4_cpu --mpi-impl=openmpi --lower-to-llvm 2>&1 | FileCheck %s --check-prefix=TYPE
// RUN: sed 's|//WIDE//||' %s | not %dhir_opt /dev/stdin %config_4_cpu --mpi-impl=openmpi --lower-to-llvm 2>&1 | FileCheck %s --check-prefix=WIDE
// RUN: sed 's|//CPLXSUM//||' %s | not %dhir_opt /dev/stdin %config_4_cpu --mpi-impl=openmpi --lower-to-llvm 2>&1 | FileCheck %s --check-prefix=CPLXSUM
// RUN: sed 's|//HALF//||' %s | not %dhir_opt /dev/stdin %config_4_cpu --mpi-impl=openmpi --lower-to-llvm 2>&1 | FileCheck %s --check-prefix=HALF
// RUN: sed 's|//BF16//||' %s | not %dhir_opt /dev/stdin %config_4_cpu --mpi-impl=openmpi --lower-to-llvm 2>&1 | FileCheck %s --check-prefix=BF16
// RUN: sed 's|//RSBHALF//||' %s | not %dhir_opt /dev/stdin %config_4_cpu --mpi-impl=openmpi --lower-to-llvm 2>&1 | FileCheck %s --check-prefix=RSBHALF
// RUN: sed 's|//BOOL//||' %s | not %dhir_opt /dev/stdin %config_4_cpu --mpi-impl=openmpi --lower-to-llvm 2>&1 | FileCheck %s --check-prefix=BOOL
// RUN: sed 's|//BOOLMAX//||' %s | not %dhir_opt /dev/stdin %config_4_cpu --mpi-impl=openmpi --lower-to-llvm 2>&1 | FileCheck %s --check-prefix=BOOLMAX
// RUN: sed 's|//FBAND//||' %s | not %dhir_opt /dev/stdin %config_4_cpu --mpi-impl=openmpi --lower-to-llvm 2>&1 | FileCheck %s --check-prefix=FBAND
// RUN: sed 's|//MINLOC//||' %s | not %dhir_opt /dev/stdin %config_4_cpu --mpi-impl=openmpi --lower-to-llvm 2>&1 | FileCheck %s --check-prefix=MINLOC
// RUN: sed 's|//OPNULL//||' %s | not %dhir_opt /dev/stdin %config_4_cpu --mpi-impl=openmpi --lower-to-llvm 2>&1 | FileCheck %s --check-prefix=OPNULL
// RUN: sed 's|//MIXED//||' %s | not %dhir_opt /dev/stdin %config_4_cpu --mpi-impl=openmpi --lower-to-llvm 2>&1 | FileCheck %s --check-prefix=MIXED
// RUN: sed 's|//MIXEDAR//||' %s | not %dhir_opt /dev/stdin %config_4_cpu --mpi-impl=openmpi --lower-to-llvm 2>&1 | FileCheck %s --check-prefix=MIXEDAR
// RUN: sed 's|//ARCOUNT//||' %s | not %dhir_opt /dev/stdin %config_4_cpu --mpi-impl=openmpi --lower-to-llvm 2>&1 | FileCheck %s --check-prefix=ARCOUNT
// RUN: sed 's|//AGCOUNT//||' %s | not %dhir_opt /dev/stdin %config_4_cpu --mpi-impl=openmpi --lower-to-llvm 2>&1 | FileCheck %s --check-prefix=AGCOUNT
// RUN: sed 's|//AGZERO//||' %s | not %dhir_opt /dev/stdin %config_4_cpu --mpi-impl=openmpi --lower-to-llvm 2>&1 | FileCheck %s --check-prefix=AGZERO
// RUN: sed 's|//RSBCOUNT//||' %s | not %dhir_opt /dev/stdin %config_4_cpu --mpi-impl=openmpi --lower-to-llvm 2>&1 | FileCheck %s --check-prefix=RSBCOUNT
// RUN: sed 's|//AGALIAS//||' %s | not %dhir_opt /dev/stdin %config_4_cpu --mpi-impl=openmpi --lower-to-llvm 2>&1 | FileCheck %s --check-prefix=AGALIAS
// RUN: sed 's|//RSBALIAS//||' %s | not %dhir_opt /dev/stdin %config_4_cpu --mpi-impl=openmpi --lower-to-llvm 2>&1 | FileCheck %s --check-prefix=RSBALIAS

// --- Element types without an MPI datatype ---

// TYPE: error: element type 'complex<f32>' has no MPI datatype in MPI lowering
func.func @complex_send(%buf: memref<4xcomplex<f32>>, %peer: i32, %tag: i32) {
  %comm = mpi.comm_world : !mpi.comm
  //TYPE// mpi.send(%buf, %tag, %peer, %comm) : memref<4xcomplex<f32>>, i32, i32
  return
}

// WIDE: error: element type 'i128' has no MPI datatype in MPI lowering
func.func @wide_send(%buf: memref<4xi128>, %peer: i32, %tag: i32) {
  %comm = mpi.comm_world : !mpi.comm
  //WIDE// mpi.send(%buf, %tag, %peer, %comm) : memref<4xi128>, i32, i32
  return
}

// A missing datatype is reported before the reduction is checked.
// CPLXSUM: error: element type 'complex<f32>' has no MPI datatype in MPI lowering
func.func @complex_sum(%buf: memref<4xcomplex<f32>>) {
  %comm = mpi.comm_world : !mpi.comm
  //CPLXSUM// mpi.allreduce(%buf, %buf, MPI_SUM, %comm) : memref<4xcomplex<f32>>, memref<4xcomplex<f32>>
  return
}

// --- Reductions MPI would compute wrongly on the transfer type ---

// f16/bf16 move as 16-bit integers, so MPI cannot add or compare them.
// HALF: error: reduction MPI_SUM on element type 'f16' is not supported in MPI lowering
func.func @half_sum(%buf: memref<4xf16>) {
  %comm = mpi.comm_world : !mpi.comm
  //HALF// mpi.allreduce(%buf, %buf, MPI_SUM, %comm) : memref<4xf16>, memref<4xf16>
  return
}

// BF16: error: reduction MPI_MAX on element type 'bf16' is not supported in MPI lowering
func.func @bf16_max(%buf: memref<4xbf16>) {
  %comm = mpi.comm_world : !mpi.comm
  //BF16// mpi.allreduce(%buf, %buf, MPI_MAX, %comm) : memref<4xbf16>, memref<4xbf16>
  return
}

// RSBHALF: error: reduction MPI_SUM on element type 'f16' is not supported in MPI lowering
func.func @half_reduce_scatter(%send: memref<8xf16>, %recv: memref<2xf16>) {
  %comm = mpi.comm_world : !mpi.comm
  //RSBHALF// mpi.reduce_scatter_block(%send, %recv, MPI_SUM, %comm) : memref<8xf16>, memref<2xf16>
  return
}

// i1 moves as bytes: a byte sum is not i1 (mod 2) addition.
// BOOL: error: reduction MPI_SUM on element type 'i1' is not supported in MPI lowering
func.func @bool_sum(%buf: memref<4xi1>) {
  %comm = mpi.comm_world : !mpi.comm
  //BOOL// mpi.allreduce(%buf, %buf, MPI_SUM, %comm) : memref<4xi1>, memref<4xi1>
  return
}

// BOOLMAX: error: reduction MPI_MAX on element type 'i1' is not supported in MPI lowering
func.func @bool_max(%buf: memref<4xi1>) {
  %comm = mpi.comm_world : !mpi.comm
  //BOOLMAX// mpi.allreduce(%buf, %buf, MPI_MAX, %comm) : memref<4xi1>, memref<4xi1>
  return
}

// FBAND: error: reduction MPI_BAND on element type 'f32' is not supported in MPI lowering
func.func @float_band(%buf: memref<4xf32>) {
  %comm = mpi.comm_world : !mpi.comm
  //FBAND// mpi.allreduce(%buf, %buf, MPI_BAND, %comm) : memref<4xf32>, memref<4xf32>
  return
}

// MINLOC needs a (value, index) pair datatype.
// MINLOC: error: reduction MPI_MINLOC on element type 'i32' is not supported in MPI lowering
func.func @int_minloc(%buf: memref<4xi32>) {
  %comm = mpi.comm_world : !mpi.comm
  //MINLOC// mpi.allreduce(%buf, %buf, MPI_MINLOC, %comm) : memref<4xi32>, memref<4xi32>
  return
}

// OPNULL: error: reduction MPI_OP_NULL on element type 'i32' is not supported in MPI lowering
func.func @int_op_null(%buf: memref<4xi32>) {
  %comm = mpi.comm_world : !mpi.comm
  //OPNULL// mpi.allreduce(%buf, %buf, MPI_OP_NULL, %comm) : memref<4xi32>, memref<4xi32>
  return
}

// --- Buffer pairs MPI would overrun or alias ---

// MIXED: error: send and receive buffers differ in element type ('f32', 'f64') in MPI lowering
func.func @mixed_gather(%send: memref<2xf32>, %recv: memref<8xf64>) {
  %comm = mpi.comm_world : !mpi.comm
  //MIXED// mpi.allgather(%send, %recv, %comm) : memref<2xf32>, memref<8xf64>
  return
}

// MIXEDAR: error: send and receive buffers differ in element type ('f32', 'f64') in MPI lowering
func.func @mixed_reduce(%send: memref<4xf32>, %recv: memref<4xf64>) {
  %comm = mpi.comm_world : !mpi.comm
  //MIXEDAR// mpi.allreduce(%send, %recv, MPI_SUM, %comm) : memref<4xf32>, memref<4xf64>
  return
}

// Allreduce writes as many elements as it sends: a shorter recvbuf overflows.
// ARCOUNT: error: send and receive buffers differ in element count (8, 4) in MPI lowering
func.func @short_reduce(%send: memref<8xf32>, %recv: memref<4xf32>) {
  %comm = mpi.comm_world : !mpi.comm
  //ARCOUNT// mpi.allreduce(%send, %recv, MPI_SUM, %comm) : memref<8xf32>, memref<4xf32>
  return
}

// Static lengths must be multiples; the exact ratio, the process count, is checked when the program runs.
// AGCOUNT: error: receive buffer (3 elements) is not a multiple of the send buffer (2 elements) in MPI lowering
func.func @ragged_gather(%send: memref<2xf32>, %recv: memref<3xf32>) {
  %comm = mpi.comm_world : !mpi.comm
  //AGCOUNT// mpi.allgather(%send, %recv, %comm) : memref<2xf32>, memref<3xf32>
  return
}

// AGZERO: error: receive buffer (4 elements) is not a multiple of the send buffer (0 elements) in MPI lowering
func.func @empty_gather(%send: memref<0xf32>, %recv: memref<4xf32>) {
  %comm = mpi.comm_world : !mpi.comm
  //AGZERO// mpi.allgather(%send, %recv, %comm) : memref<0xf32>, memref<4xf32>
  return
}

// RSBCOUNT: error: send buffer (3 elements) is not a multiple of the receive buffer (2 elements) in MPI lowering
func.func @ragged_reduce_scatter(%send: memref<3xf32>, %recv: memref<2xf32>) {
  %comm = mpi.comm_world : !mpi.comm
  //RSBCOUNT// mpi.reduce_scatter_block(%send, %recv, MPI_SUM, %comm) : memref<3xf32>, memref<2xf32>
  return
}

// Only allreduce has an in-place form the lowering uses; other collectives must not alias.
// AGALIAS: error: send and receive buffers are the same memref, which MPI does not allow for this operation
func.func @aliased_gather(%buf: memref<8xf32>) {
  %comm = mpi.comm_world : !mpi.comm
  //AGALIAS// mpi.allgather(%buf, %buf, %comm) : memref<8xf32>, memref<8xf32>
  return
}

// RSBALIAS: error: send and receive buffers are the same memref, which MPI does not allow for this operation
func.func @aliased_reduce_scatter(%buf: memref<8xf32>) {
  %comm = mpi.comm_world : !mpi.comm
  //RSBALIAS// mpi.reduce_scatter_block(%buf, %buf, MPI_SUM, %comm) : memref<8xf32>, memref<8xf32>
  return
}
