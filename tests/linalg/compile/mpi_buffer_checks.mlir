// REQUIRES: tier0
// DHIR-CATEGORY: mpi-lowering
// The MPI lowering checks at run time what a buffer's type cannot show
// (tests/linalg/handwritten/mpi_buffer_checks.mlir runs these checks):
// - a dynamic shape: its i64 element count must fit MPI's int count; it was
//   truncated to an i32 unchecked, and the allreduce count check compared the
//   truncated counts;
// - dynamic strides of a non-identity layout: the strides of the descriptor
//   must be row-major contiguous; only dhir-to-mpi checked them.
// A static shape with an identity layout needs no check.
// RUN: %dhir_opt %s --dhir-convert-mpi-to-llvm | FileCheck %s

// CHECK-DAG: llvm.mlir.global internal constant @__dhir_mpi_what_mpi_send_buffer("mpi.send buffer\00")
// CHECK-DAG: llvm.mlir.global internal constant @__dhir_mpi_size_format("error: %s: %lld elements, more than an MPI count (int) holds\0A\00")
// CHECK-DAG: llvm.mlir.global internal constant @__dhir_mpi_layout_format("error: %s is not contiguous in memory, as MPI needs\0A\00")
// CHECK-LABEL: llvm.func internal @__dhir_mpi_check_buffer(
// CHECK-SAME: %[[COMM:.*]]: i32, %[[WHAT:.*]]: !llvm.ptr, %[[COUNT:.*]]: i64, %[[CONTIG:.*]]: i1)
// CHECK: llvm.cond_br %[[CONTIG]], ^[[OK:.*]], ^[[NOTCONTIG:[^ ]*]]
// CHECK: ^[[NOTCONTIG]]:
// CHECK: llvm.call @dprintf(
// CHECK: llvm.call @MPI_Abort(%[[COMM]],
// CHECK: ^[[OK]]:
// CHECK: %[[MAX:.*]] = llvm.mlir.constant(2147483647 : i64) : i64
// CHECK: %[[BIG:.*]] = llvm.icmp "sgt" %[[COUNT]], %[[MAX]] : i64
// CHECK: llvm.cond_br %[[BIG]]
// CHECK: llvm.call @dprintf(
// CHECK: llvm.call @MPI_Abort(%[[COMM]],
// CHECK: llvm.return

module attributes {dlti.dl_spec = #dlti.dl_spec<"MPI:Implementation" = "MPICH">} {

// CHECK-LABEL: func.func @dynamic_shape(
// CHECK: %[[S0:.*]] = llvm.extractvalue %{{.*}}[3, 0]
// CHECK: %[[S1:.*]] = llvm.extractvalue %{{.*}}[3, 1]
// CHECK: %[[N:.*]] = llvm.mul %[[S0]], %[[S1]] : i64
// CHECK: %[[TRUE:.*]] = llvm.mlir.constant(true) : i1
// CHECK: llvm.call @__dhir_mpi_check_buffer(%{{.*}}, %{{.*}}, %[[N]], %[[TRUE]])
// CHECK: %[[N32:.*]] = llvm.trunc %[[N]] : i64 to i32
// CHECK: llvm.call @MPI_Send(%{{.*}}, %[[N32]],
func.func @dynamic_shape(%buf: memref<?x?xi8>, %dest: i32) {
  %comm = mpi.comm_world : !mpi.comm
  %tag = arith.constant 0 : i32
  mpi.send(%buf, %tag, %dest, %comm) : memref<?x?xi8>, i32, i32
  return
}

// The allreduce count check compares the i64 counts, before they are truncated.
// CHECK-LABEL: func.func @dynamic_allreduce(
// CHECK: %[[RECV:.*]] = llvm.extractvalue %{{.*}}[3, 0]
// CHECK: llvm.call @__dhir_mpi_check_buffer(%{{.*}}, %{{.*}}, %[[RECV]],
// CHECK: %[[SEND:.*]] = llvm.extractvalue %{{.*}}[3, 0]
// CHECK: llvm.call @__dhir_mpi_check_buffer(%{{.*}}, %{{.*}}, %[[SEND]],
// CHECK: llvm.call @__dhir_mpi_check_count(%{{.*}}, %{{.*}}, %[[RECV]], %[[SEND]],
// CHECK: llvm.call @MPI_Allreduce(
func.func @dynamic_allreduce(%a: memref<?xf32>, %b: memref<?xf32>) {
  %comm = mpi.comm_world : !mpi.comm
  mpi.allreduce(%a, %b, MPI_SUM, %comm) : memref<?xf32>, memref<?xf32>
  return
}

// CHECK-LABEL: func.func @dynamic_stride(
// CHECK: %[[SIZE:.*]] = llvm.extractvalue %[[D:.*]][3, 0]
// CHECK: %[[STRIDE:.*]] = llvm.extractvalue %[[D]][4, 0]
// CHECK: %[[MATCH:.*]] = llvm.icmp "eq" %[[STRIDE]],
// CHECK: llvm.or %{{.*}}, %[[MATCH]] : i1
// CHECK: llvm.call @__dhir_mpi_check_buffer(%{{.*}}, %{{.*}}, %[[SIZE]], %{{.*}})
// CHECK: llvm.call @MPI_Send(
func.func @dynamic_stride(%m: memref<8x8xf32>, %j: index, %dest: i32) {
  %col = memref.subview %m[0, %j] [8, 1] [1, 1] : memref<8x8xf32> to memref<8xf32, strided<[8], offset: ?>>
  %cast = memref.cast %col : memref<8xf32, strided<[8], offset: ?>> to memref<8xf32, strided<[?], offset: ?>>
  %comm = mpi.comm_world : !mpi.comm
  %tag = arith.constant 0 : i32
  mpi.send(%cast, %tag, %dest, %comm) : memref<8xf32, strided<[?], offset: ?>>, i32, i32
  return
}

// CHECK-LABEL: func.func @static_shape(
// CHECK-NOT: __dhir_mpi_check_buffer
// CHECK: llvm.call @MPI_Send(
// CHECK-NOT: __dhir_mpi_check_buffer
// CHECK: return
func.func @static_shape(%buf: memref<4x8xf32>, %dest: i32) {
  %comm = mpi.comm_world : !mpi.comm
  %tag = arith.constant 0 : i32
  mpi.send(%buf, %tag, %dest, %comm) : memref<4x8xf32>, i32, i32
  return
}

}
