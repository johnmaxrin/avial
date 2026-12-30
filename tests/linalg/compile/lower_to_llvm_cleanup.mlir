// REQUIRES: tier0
// DHIR-CATEGORY: cleanup
// dhir-to-mpi compares the rank's node with the task's for every task, with a new constant each time. lower-to-llvm
// starts by removing such repetition, but none of the tasks, the calls that exchange their results or the barrier.
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --mpi-impl=%mpi_impl --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi -o %t.mpi.mlir
// RUN: FileCheck %s --check-prefix=MPI --input-file=%t.mpi.mlir
// RUN: %dhir_opt %t.mpi.mlir --dhir-lower-to-llvm -o %t.llvm.mlir
// RUN: FileCheck %s --check-prefix=ONCE --input-file=%t.llvm.mlir
// RUN: FileCheck %s --check-prefix=KEPT --input-file=%t.llvm.mlir

// Count rank checks after the entry alias vote. The vote has its own comparisons.
// Three ops, two nodes.
// MPI:         mpi.allreduce
// MPI:         scf.if
// MPI-COUNT-6: arith.cmpi eq
// MPI-NOT:     arith.cmpi eq

// ONCE:         llvm.call @MPI_Allreduce(
// ONCE-COUNT-2: llvm.icmp "eq"
// ONCE-NOT:     llvm.icmp "eq"

// KEPT-LABEL: llvm.func @chain(
// KEPT-NOT:     llvm.fmul
// KEPT-COUNT-2: llvm.fadd
// KEPT:         llvm.call @dhir_comm_{{[a-z]+}}(
// KEPT-COUNT-2: llvm.fmul
// KEPT:         llvm.call @dhir_comm_{{[a-z]+}}(
// KEPT-COUNT-2: llvm.fmul
// KEPT:         llvm.call @dhir_comm_{{[a-z]+}}(
// The ordered path retains the three original operations without exchanges.
// KEPT:         llvm.fadd
// KEPT-COUNT-2: llvm.fmul
// KEPT-NOT:     llvm.call @dhir_comm_
// KEPT:         llvm.call @MPI_Barrier(
func.func @chain(%a: memref<4x4xf32> {dhir.replicated}, %b: memref<4x4xf32>, %c: memref<4x4xf32> {dhir.replicated}, %d: memref<4x4xf32> {dhir.replicated}) {
  linalg.add ins(%a, %a : memref<4x4xf32>, memref<4x4xf32>) outs(%b : memref<4x4xf32>)
  linalg.matmul ins(%a, %b : memref<4x4xf32>, memref<4x4xf32>) outs(%c : memref<4x4xf32>)
  linalg.matmul ins(%a, %c : memref<4x4xf32>, memref<4x4xf32>) outs(%d : memref<4x4xf32>)
  return
}
