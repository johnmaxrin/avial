// REQUIRES: tier0
// DHIR-CATEGORY: mpi-lowering
// Dynamic strides can't be checked statically: dhir-to-mpi passes the buffer to
// the MPI op as it is, and the MPI lowering checks its strides when the program
// runs (tests/linalg/compile/mpi_buffer_checks.mlir).
// RUN: %dhir_opt %s %config_4_cpu --std-to-dhir --linalg-to-dhir --dhir-to-mpi --skip-mpi-init | FileCheck %s
// RUN: %dhir_opt %s %config_4_cpu --mpi-impl=mpich --std-to-dhir --linalg-to-dhir --dhir-to-mpi --skip-mpi-init --lower-to-llvm | FileCheck %s --check-prefix=LLVM

// CHECK-LABEL: func.func @dyn_out
// CHECK-NOT: cf.assert
// CHECK: mpi.recv(%{{.*}}) : memref<{{.*}}strided<[?, ?], offset: ?>>
// LLVM-LABEL: llvm.func @dyn_out
// LLVM: llvm.call @__dhir_mpi_check_buffer(
// LLVM: llvm.call @MPI_Recv(
func.func @dyn_out(%a: memref<8x5xf32>, %b: memref<5x6xf32>,
                   %c: memref<8x6xf32, strided<[?, ?], offset: ?>>) {
  linalg.matmul ins(%a, %b : memref<8x5xf32>, memref<5x6xf32>)
                outs(%c : memref<8x6xf32, strided<[?, ?], offset: ?>>)
  return
}
