// REQUIRES: tier1, mpi
// DHIR-CATEGORY: mpi-lowering
// What a buffer's type cannot show, the MPI lowering checks when the program
// runs: a dynamic shape must have at most INT32_MAX elements (MPI's int count;
// a larger count was truncated, and part of the buffer was silently not sent),
// and a layout its type does not show to be contiguous must be (a strided view
// was sent as if it were). The driver passes descriptors of its own: a row of
// a matrix, all 8 columns of 4 of its rows and small dynamic shapes pass; a
// column, the first 3 columns of 4 rows (static strides, dynamic size), and a
// 65537 x 65536 byte buffer (2^32 + 65536 elements, truncated to 65536), must
// abort with the check's message.
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --skip-mpi-init --lower-to-llvm" %run_mpi %s --driver %S/mpi_buffer_checks_driver.c --np 2 --config %configs/system_config_2_cpu.json | FileCheck %s
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --skip-mpi-init --lower-to-llvm" %run_mpi %s --driver %S/mpi_buffer_checks_driver.c --np 2 --config %configs/system_config_2_cpu.json --expect-fail -- column 2>&1 | FileCheck %s --check-prefix=COLUMN
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --skip-mpi-init --lower-to-llvm" %run_mpi %s --driver %S/mpi_buffer_checks_driver.c --np 2 --config %configs/system_config_2_cpu.json --expect-fail -- narrow 2>&1 | FileCheck %s --check-prefix=COLUMN
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --skip-mpi-init --lower-to-llvm" %run_mpi %s --driver %S/mpi_buffer_checks_driver.c --np 2 --config %configs/system_config_2_cpu.json --expect-fail -- huge 2>&1 | FileCheck %s --check-prefix=HUGE

// CHECK: PASS
// COLUMN: error: mpi.send buffer is not contiguous in memory, as MPI needs
// HUGE: error: mpi.{{send|recv}} buffer: 4295032832 elements, more than an MPI count (int) holds

func.func @send_view(%v: memref<?xf32, strided<[?], offset: ?>>, %dest: i32) {
  %comm = mpi.comm_world : !mpi.comm
  %tag = arith.constant 0 : i32
  mpi.send(%v, %tag, %dest, %comm) : memref<?xf32, strided<[?], offset: ?>>, i32, i32
  return
}

func.func @send_columns(%v: memref<4x?xf32, strided<[8, 1]>>, %dest: i32) {
  %comm = mpi.comm_world : !mpi.comm
  %tag = arith.constant 2 : i32
  mpi.send(%v, %tag, %dest, %comm) : memref<4x?xf32, strided<[8, 1]>>, i32, i32
  return
}

func.func @recv_tagged(%v: memref<?xf32>, %src: i32) {
  %comm = mpi.comm_world : !mpi.comm
  %tag = arith.constant 2 : i32
  mpi.recv(%v, %tag, %src, %comm) : memref<?xf32>, i32, i32
  return
}

func.func @recv_floats(%v: memref<?xf32>, %src: i32) {
  %comm = mpi.comm_world : !mpi.comm
  %tag = arith.constant 0 : i32
  mpi.recv(%v, %tag, %src, %comm) : memref<?xf32>, i32, i32
  return
}

func.func @send_bytes(%v: memref<?x?xi8>, %dest: i32) {
  %comm = mpi.comm_world : !mpi.comm
  %tag = arith.constant 1 : i32
  mpi.send(%v, %tag, %dest, %comm) : memref<?x?xi8>, i32, i32
  return
}

func.func @recv_bytes(%v: memref<?x?xi8>, %src: i32) {
  %comm = mpi.comm_world : !mpi.comm
  %tag = arith.constant 1 : i32
  mpi.recv(%v, %tag, %src, %comm) : memref<?x?xi8>, i32, i32
  return
}
