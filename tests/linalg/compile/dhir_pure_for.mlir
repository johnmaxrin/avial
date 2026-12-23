// REQUIRES: tier0
// DHIR-CATEGORY: control-flow
// A pure scf.for beside the tasks must be cloned ahead of them, so that its results are defined where they use them.
// RUN: %dhir_opt %s %config_4_cpu --std-to-dhir --linalg-to-dhir --distribute-min-work=0 --dhir-to-mpi --skip-mpi-init | FileCheck %s --check-prefix=MPI_IR
// RUN: %dhir_opt %s %config_4_cpu --mpi-impl=mpich --std-to-dhir --linalg-to-dhir --distribute-min-work=0 --dhir-to-mpi --skip-mpi-init --lower-to-llvm | FileCheck %s

// MPI_IR-LABEL: func.func @pure_for_index
// MPI_IR: scf.for
// MPI_IR: arith.addi
// MPI_IR: memref.subview
// MPI_IR: mpi.barrier

// CHECK: llvm.func @pure_for_index
func.func @pure_for_index(%in: memref<8x4xf32>, %out: memref<4x4xf32>) {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %off = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %c0) -> (index) {
    %next = arith.addi %acc, %c2 : index
    scf.yield %next : index
  }
  %sv = memref.subview %in[%off, 0] [4, 4] [1, 1] : memref<8x4xf32> to memref<4x4xf32, strided<[4, 1], offset: ?>>
  linalg.add ins(%sv, %sv : memref<4x4xf32, strided<[4, 1], offset: ?>>, memref<4x4xf32, strided<[4, 1], offset: ?>>) outs(%out : memref<4x4xf32>)
  return
}
