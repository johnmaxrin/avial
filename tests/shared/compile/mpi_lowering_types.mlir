// REQUIRES: tier0
// DHIR-CATEGORY: mpi-lowering
// Element types the lowering moves as same-size integers (i1, f16, bf16, index),
// and every legal reduction, use each implementation's real handles and symbols.
// RUN: %dhir_opt %s %config_4_cpu --mpi-impl=openmpi --lower-to-llvm | FileCheck %s --check-prefix=OMPI
// RUN: %dhir_opt %s %config_4_cpu --mpi-impl=mpich --lower-to-llvm | FileCheck %s --check-prefix=MPICH
// RUN: %dhir_opt %s %config_4_cpu --mpi-impl=openmpi --lower-to-llvm | FileCheck %s --check-prefix=HELPER

// Open MPI exports its predefined handles as globals: datatypes ompi_mpi_<type>, ops ompi_mpi_op_<op>.
// OMPI-DAG: llvm.mlir.global external @ompi_mpi_uint8_t()
// OMPI-DAG: llvm.mlir.global external @ompi_mpi_uint16_t()
// OMPI-DAG: llvm.mlir.global external @ompi_mpi_int64_t()
// OMPI-DAG: llvm.mlir.global external @ompi_mpi_float()
// OMPI-DAG: llvm.mlir.global external @ompi_mpi_double()
// OMPI-DAG: llvm.mlir.global external @ompi_mpi_int32_t()
// OMPI-DAG: llvm.mlir.global external @ompi_mpi_op_sum()
// OMPI-DAG: llvm.mlir.global external @ompi_mpi_op_max()
// OMPI-DAG: llvm.mlir.global external @ompi_mpi_op_lor()
// OMPI-DAG: llvm.mlir.global external @ompi_mpi_op_min()
// OMPI-DAG: llvm.mlir.global external @ompi_mpi_op_prod()
// OMPI-DAG: llvm.mlir.global external @ompi_mpi_op_land()
// OMPI-DAG: llvm.mlir.global external @ompi_mpi_op_band()
// OMPI-DAG: llvm.mlir.global external @ompi_mpi_op_bor()
// OMPI-DAG: llvm.mlir.global external @ompi_mpi_op_lxor()
// OMPI-DAG: llvm.mlir.global external @ompi_mpi_op_bxor()

// OMPI-LABEL: llvm.func @send_types
// i1 elements are stored as bytes: moved as uint8, addressed with i1 GEPs.
// OMPI: llvm.getelementptr %{{.*}}[%{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, i1
// OMPI: llvm.mlir.addressof @ompi_mpi_uint8_t
// OMPI: llvm.call @MPI_Send
// OMPI: llvm.mlir.addressof @ompi_mpi_uint16_t
// OMPI: llvm.call @MPI_Send
// OMPI: llvm.mlir.addressof @ompi_mpi_uint16_t
// OMPI: llvm.call @MPI_Recv
// index elements use the lowered index type for addressing and the datatype.
// OMPI: llvm.getelementptr %{{.*}}[%{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, i64
// OMPI: llvm.mlir.addressof @ompi_mpi_int64_t
// OMPI: llvm.call @MPI_Recv

// MPICH-LABEL: llvm.func @send_types
// MPI_UINT8_T, MPI_UINT16_T, MPI_UINT16_T, MPI_INT64_T
// MPICH: llvm.mlir.constant(1275068731 : i32) : i32
// MPICH: llvm.call @MPI_Send
// MPICH: llvm.mlir.constant(1275068988 : i32) : i32
// MPICH: llvm.call @MPI_Send
// MPICH: llvm.mlir.constant(1275068988 : i32) : i32
// MPICH: llvm.call @MPI_Recv
// MPICH: llvm.mlir.constant(1275070522 : i32) : i32
// MPICH: llvm.call @MPI_Recv
func.func @send_types(%flags: memref<8xi1>, %h: memref<4xf16>, %b: memref<4xbf16>, %x: memref<4xindex>,
                      %peer: i32, %tag: i32) {
  %comm = mpi.comm_world : !mpi.comm
  mpi.send(%flags, %tag, %peer, %comm) : memref<8xi1>, i32, i32
  mpi.send(%h, %tag, %peer, %comm) : memref<4xf16>, i32, i32
  mpi.recv(%b, %tag, %peer, %comm) : memref<4xbf16>, i32, i32
  mpi.recv(%x, %tag, %peer, %comm) : memref<4xindex>, i32, i32
  return
}

// A rank-0 memref holds one element. An op with an !mpi.retval result lowers to the same call.
// OMPI-LABEL: llvm.func @scalar_send
// OMPI: %[[ONE64:.*]] = llvm.mlir.constant(1 : i64) : i64
// OMPI: %[[ONE:.*]] = llvm.trunc %[[ONE64]] : i64 to i32
// OMPI: llvm.mlir.addressof @ompi_mpi_double
// OMPI: llvm.call @MPI_Send(%{{.*}}, %[[ONE]], {{.*}}) : (!llvm.ptr, i32, !llvm.ptr, i32, i32, !llvm.ptr) -> i32
// MPICH-LABEL: llvm.func @scalar_send
// MPICH: %[[ONE64:.*]] = llvm.mlir.constant(1 : i64) : i64
// MPICH: %[[ONE:.*]] = llvm.trunc %[[ONE64]] : i64 to i32
// MPI_DOUBLE
// MPICH: llvm.mlir.constant(1275070475 : i32) : i32
// MPICH: llvm.call @MPI_Send(%{{.*}}, %[[ONE]], {{.*}}) : (!llvm.ptr, i32, i32, i32, i32, i32) -> i32
func.func @scalar_send(%s: memref<f64>, %peer: i32, %tag: i32) {
  %comm = mpi.comm_world : !mpi.comm
  %rv = mpi.send(%s, %tag, %peer, %comm) : memref<f64>, i32, i32 -> !mpi.retval
  return
}

// OMPI-LABEL: llvm.func @collectives
// OMPI: llvm.mlir.addressof @ompi_mpi_float
// OMPI: llvm.mlir.addressof @ompi_mpi_op_sum
// OMPI: llvm.call @MPI_Allreduce
// In-place reduction passes MPI_IN_PLACE (1 in Open MPI) as the send buffer.
// OMPI: %[[INPLACE:.*]] = llvm.mlir.constant(1 : i64) : i64
// OMPI: %[[IP:.*]] = llvm.inttoptr %[[INPLACE]] : i64 to !llvm.ptr
// OMPI: llvm.mlir.addressof @ompi_mpi_int32_t
// OMPI: llvm.mlir.addressof @ompi_mpi_op_max
// OMPI: llvm.call @MPI_Allreduce(%[[IP]],
// OMPI: llvm.mlir.addressof @ompi_mpi_uint8_t
// OMPI: llvm.mlir.addressof @ompi_mpi_op_lor
// OMPI: llvm.call @MPI_Allreduce
// OMPI: llvm.call @MPI_Allgather
// OMPI: llvm.call @MPI_Reduce_scatter_block
// OMPI: llvm.call @MPI_Barrier

// MPICH-LABEL: llvm.func @collectives
// MPI_FLOAT, MPI_SUM
// MPICH: llvm.mlir.constant(1275069450 : i32) : i32
// MPICH: llvm.mlir.constant(1476395011 : i32) : i32
// MPICH: llvm.call @MPI_Allreduce
// In-place reduction passes MPI_IN_PLACE (-1 in MPICH) as the send buffer.
// MPICH: %[[INPLACE:.*]] = llvm.mlir.constant(-1 : i64) : i64
// MPICH: %[[IP:.*]] = llvm.inttoptr %[[INPLACE]] : i64 to !llvm.ptr
// MPI_INT32_T, MPI_MAX
// MPICH: llvm.mlir.constant(1275069497 : i32) : i32
// MPICH: llvm.mlir.constant(1476395009 : i32) : i32
// MPICH: llvm.call @MPI_Allreduce(%[[IP]],
// MPI_UINT8_T, MPI_LOR
// MPICH: llvm.mlir.constant(1275068731 : i32) : i32
// MPICH: llvm.mlir.constant(1476395015 : i32) : i32
// MPICH: llvm.call @MPI_Allreduce
// Allgather: (sendbuf, sendcount, MPI_FLOAT, recvbuf, recvcount = sendcount, MPI_FLOAT, comm)
// MPICH: %[[AGT:.*]] = llvm.mlir.constant(1275069450 : i32) : i32
// MPICH: llvm.call @MPI_Allgather(%{{.*}}, %[[AGN:[^,]*]], %[[AGT]], %{{.*}}, %[[AGN]], %[[AGT]], %{{.*}})
// Reduce_scatter_block: (sendbuf, recvbuf, recvcount, MPI_FLOAT, MPI_SUM, comm)
// MPICH: %[[RST:.*]] = llvm.mlir.constant(1275069450 : i32) : i32
// MPICH: %[[RSO:.*]] = llvm.mlir.constant(1476395011 : i32) : i32
// MPICH: llvm.call @MPI_Reduce_scatter_block(%{{.*}}, %{{.*}}, %{{.*}}, %[[RST]], %[[RSO]], %{{.*}})
// MPICH: llvm.call @MPI_Barrier
func.func @collectives(%fin: memref<8xf32>, %fout: memref<8xf32>, %imax: memref<8xi32>, %flags: memref<8xi1>,
                       %part: memref<2xf32>, %all: memref<8xf32>) {
  %comm = mpi.comm_world : !mpi.comm
  mpi.allreduce(%fin, %fout, MPI_SUM, %comm) : memref<8xf32>, memref<8xf32>
  mpi.allreduce(%imax, %imax, MPI_MAX, %comm) : memref<8xi32>, memref<8xi32>
  mpi.allreduce(%flags, %flags, MPI_LOR, %comm) : memref<8xi1>, memref<8xi1>
  mpi.allgather(%part, %all, %comm) : memref<2xf32>, memref<8xf32>
  mpi.reduce_scatter_block(%fin, %part, MPI_SUM, %comm) : memref<8xf32>, memref<2xf32>
  mpi.barrier(%comm)
  return
}

// The remaining legal reductions, so every op handle is checked for both implementations.
// OMPI-LABEL: llvm.func @reduction_ops
// OMPI: llvm.mlir.addressof @ompi_mpi_op_min
// OMPI: llvm.call @MPI_Allreduce
// OMPI: llvm.mlir.addressof @ompi_mpi_op_prod
// OMPI: llvm.call @MPI_Allreduce
// OMPI: llvm.mlir.addressof @ompi_mpi_op_land
// OMPI: llvm.call @MPI_Allreduce
// OMPI: llvm.mlir.addressof @ompi_mpi_op_band
// OMPI: llvm.call @MPI_Allreduce
// OMPI: llvm.mlir.addressof @ompi_mpi_op_bor
// OMPI: llvm.call @MPI_Allreduce
// OMPI: llvm.mlir.addressof @ompi_mpi_op_lxor
// OMPI: llvm.call @MPI_Allreduce
// OMPI: llvm.mlir.addressof @ompi_mpi_op_bxor
// OMPI: llvm.call @MPI_Allreduce
// OMPI: llvm.mlir.addressof @ompi_mpi_double
// OMPI: llvm.mlir.addressof @ompi_mpi_op_min
// OMPI: llvm.call @MPI_Allreduce

// MPICH-LABEL: llvm.func @reduction_ops
// MPI_MIN, MPI_PROD, MPI_LAND, MPI_BAND, MPI_BOR, MPI_LXOR, MPI_BXOR
// MPICH: llvm.mlir.constant(1476395010 : i32) : i32
// MPICH: llvm.call @MPI_Allreduce
// MPICH: llvm.mlir.constant(1476395012 : i32) : i32
// MPICH: llvm.call @MPI_Allreduce
// MPICH: llvm.mlir.constant(1476395013 : i32) : i32
// MPICH: llvm.call @MPI_Allreduce
// MPICH: llvm.mlir.constant(1476395014 : i32) : i32
// MPICH: llvm.call @MPI_Allreduce
// MPICH: llvm.mlir.constant(1476395016 : i32) : i32
// MPICH: llvm.call @MPI_Allreduce
// MPICH: llvm.mlir.constant(1476395017 : i32) : i32
// MPICH: llvm.call @MPI_Allreduce
// MPICH: llvm.mlir.constant(1476395018 : i32) : i32
// MPICH: llvm.call @MPI_Allreduce
// MPI_DOUBLE, MPI_MIN
// MPICH: llvm.mlir.constant(1275070475 : i32) : i32
// MPICH: llvm.mlir.constant(1476395010 : i32) : i32
// MPICH: llvm.call @MPI_Allreduce
func.func @reduction_ops(%a: memref<4xi32>, %b: memref<4xi32>, %d: memref<4xf64>) {
  %comm = mpi.comm_world : !mpi.comm
  mpi.allreduce(%a, %b, MPI_MIN, %comm) : memref<4xi32>, memref<4xi32>
  mpi.allreduce(%a, %b, MPI_PROD, %comm) : memref<4xi32>, memref<4xi32>
  mpi.allreduce(%a, %b, MPI_LAND, %comm) : memref<4xi32>, memref<4xi32>
  mpi.allreduce(%a, %b, MPI_BAND, %comm) : memref<4xi32>, memref<4xi32>
  mpi.allreduce(%a, %b, MPI_BOR, %comm) : memref<4xi32>, memref<4xi32>
  mpi.allreduce(%a, %b, MPI_LXOR, %comm) : memref<4xi32>, memref<4xi32>
  mpi.allreduce(%a, %b, MPI_BXOR, %comm) : memref<4xi32>, memref<4xi32>
  mpi.allreduce(%d, %d, MPI_MIN, %comm) : memref<4xf64>, memref<4xf64>
  return
}

// Collectives check buffer lengths against the communicator size when the program runs, through one helper
// per module: allgather and reduce_scatter_block always, allreduce only with a dynamic shape. The helper
// takes (comm, message, actual count, base count, per process) and aborts unless actual = base (x size).
// HELPER: llvm.mlir.global internal constant @__dhir_mpi_count_format("error: %s: %lld elements, expected %lld\0A\00")
// HELPER: llvm.func internal @__dhir_mpi_check_count(%[[COMM:.*]]: !llvm.ptr, %[[WHAT:.*]]: !llvm.ptr, %[[ACT:.*]]: i64, %[[BASE:.*]]: i64, %[[PER:.*]]: i1)
// HELPER: llvm.call @MPI_Comm_size(%[[COMM]], %{{.*}})
// HELPER: %[[SIZE:.*]] = llvm.sext %{{.*}} : i32 to i64
// HELPER: %[[FACTOR:.*]] = llvm.select %[[PER]], %[[SIZE]], %{{.*}} : i1, i64
// HELPER: %[[EXP:.*]] = llvm.mul %[[BASE]], %[[FACTOR]]
// HELPER: %[[OK:.*]] = llvm.icmp "eq" %[[ACT]], %[[EXP]]
// HELPER: llvm.cond_br %[[OK]], ^[[MATCH:bb[0-9]+]], ^[[MISMATCH:bb[0-9]+]]
// HELPER: ^[[MISMATCH]]:
// HELPER: llvm.call @dprintf(%{{.*}}, %{{.*}}, %[[WHAT]], %[[ACT]], %[[EXP]]) vararg
// HELPER: llvm.call @MPI_Abort(%[[COMM]], %{{.*}})
// The process ends itself too, as MPI_Abort may return.
// HELPER: llvm.call @_exit(%{{.*}})
// HELPER-NEXT: llvm.unreachable
// HELPER: ^[[MATCH]]:
// HELPER-NEXT: llvm.return

// OMPI-LABEL: llvm.func @count_checks
// A static allreduce was checked when compiling.
// OMPI-NOT: @__dhir_mpi_check_count
// OMPI: llvm.call @MPI_Allreduce
// A dynamic one compares the receive count with the send count.
// OMPI: %[[W1:.*]] = llvm.mlir.addressof @__dhir_mpi_allreduce_what
// OMPI: %[[NOT_PER:.*]] = llvm.mlir.constant(false) : i1
// OMPI: llvm.call @__dhir_mpi_check_count(%{{.*}}, %[[W1]], %{{.*}}, %{{.*}}, %[[NOT_PER]])
// OMPI-NEXT: llvm.call @MPI_Allreduce
// OMPI: %[[W2:.*]] = llvm.mlir.addressof @__dhir_mpi_allgather_what
// OMPI: %[[PER:.*]] = llvm.mlir.constant(true) : i1
// OMPI: llvm.call @__dhir_mpi_check_count(%{{.*}}, %[[W2]], %{{.*}}, %{{.*}}, %[[PER]])
// OMPI-NEXT: llvm.call @MPI_Allgather
// OMPI: %[[W3:.*]] = llvm.mlir.addressof @__dhir_mpi_reduce_scatter_block_what
// OMPI: llvm.call @__dhir_mpi_check_count(%{{.*}}, %[[W3]], %{{.*}}, %{{.*}}, %{{.*}})
// OMPI-NEXT: llvm.call @MPI_Reduce_scatter_block
// MPICH passes the communicator as an i32 handle.
// MPICH-LABEL: llvm.func @count_checks
// MPICH: llvm.call @__dhir_mpi_check_count(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (i32, !llvm.ptr, i64, i64, i1) -> ()
// MPICH-NEXT: llvm.call @MPI_Allreduce
func.func @count_checks(%a: memref<4xf32>, %b: memref<4xf32>, %da: memref<?xf32>, %db: memref<?xf32>,
                        %part: memref<2xf32>, %all: memref<8xf32>) {
  %comm = mpi.comm_world : !mpi.comm
  mpi.allreduce(%a, %b, MPI_SUM, %comm) : memref<4xf32>, memref<4xf32>
  mpi.allreduce(%da, %db, MPI_SUM, %comm) : memref<?xf32>, memref<?xf32>
  mpi.allgather(%part, %all, %comm) : memref<2xf32>, memref<8xf32>
  mpi.reduce_scatter_block(%all, %part, MPI_SUM, %comm) : memref<8xf32>, memref<2xf32>
  return
}
