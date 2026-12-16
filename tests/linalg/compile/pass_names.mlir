// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// The passes behind dhir-pipeline run on their own under their registered names.

// RUN: %dhir_opt %s --dhir-attach-topology=config=%config_4_cpu --convert-affine-to-dhir --lower-affine --convert-std-to-dhir --dhir-lower-replicate --dhir-lower-converge -o %t.passes.mlir
// RUN: %dhir_opt %s --dhir-attach-topology=config=%config_4_cpu --dhir-pipeline="affine-to-dhir std-to-dhir lower-replicate lower-converge" -o %t.pipeline.mlir
// RUN: diff %t.passes.mlir %t.pipeline.mlir
// dhir-pipeline's linalg-to-dhir stage: convert-linalg-to-dhir, dhir-parallelize-tasks, convert-linalg-to-loops.
// RUN: %dhir_opt %S/task_parallel_loops.mlir --dhir-attach-topology=config=%config_4_cpu --convert-linalg-to-dhir --dhir-parallelize-tasks --convert-linalg-to-loops -o %t.linalg.passes.mlir
// RUN: %dhir_opt %S/task_parallel_loops.mlir --dhir-attach-topology=config=%config_4_cpu --dhir-pipeline=linalg-to-dhir -o %t.linalg.pipeline.mlir
// RUN: diff %t.linalg.passes.mlir %t.linalg.pipeline.mlir

// RUN: %dhir_opt %t.passes.mlir --dhir-pipeline="dhir-to-mpi emit-mpi-init=true" -o %t.mpi.mlir
// RUN: %dhir_opt %t.mpi.mlir --dhir-convert-mpi-to-llvm 2>%t.tompi.stderr | FileCheck %s --check-prefix=TOMPI
// RUN: FileCheck %s --check-prefix=WARN --input-file=%t.tompi.stderr --implicit-check-not="see current operation"
// RUN: %dhir_opt %t.mpi.mlir --dhir-lower-to-llvm 2>%t.llvm.stderr | FileCheck %s --check-prefix=LLVM
// RUN: FileCheck %s --check-prefix=WARN --input-file=%t.llvm.stderr --implicit-check-not="see current operation"
// RUN: %dhir_opt %s --dhir-attach-topology="config=%config_4_cpu mpi-impl=openmpi" --dhir-strip-mpi-dlti | FileCheck %s --check-prefix=STRIP

// WARN: warning: no "MPI:Implementation" in DLTI, defaulting to MPICH (set mpi-impl on dhir-attach-topology, or pass --mpi-impl with the original interface)
// TOMPI: llvm.call @MPI_Init(
// LLVM: llvm.func @square(
// LLVM-NOT: dhir.
// STRIP: dhir.target_devices
// STRIP-NOT: MPI:Implementation

func.func @square(%a: memref<8x8xf32>, %b: memref<8x8xf32>) {
  affine.for %i = 0 to 8 {
    affine.for %j = 0 to 8 {
      %0 = affine.load %a[%i, %j] : memref<8x8xf32>
      %1 = arith.mulf %0, %0 : f32
      affine.store %1, %b[%i, %j] : memref<8x8xf32>
    }
  }
  return
}
