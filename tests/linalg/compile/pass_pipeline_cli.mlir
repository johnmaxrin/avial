// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// dhir-opt takes MLIR pass pipelines: dhir-attach-topology plus dhir-pipeline
// gives the same output as the original <input> <config.json> [stage flags]
// interface, and upstream passes run in the same invocation.

// dhir-opt runs upstream passes too: here the bufferization passes
// dhir-bufferize wraps, without its deallocation step.
// RUN: %dhir_opt %s --one-shot-bufferize=bufferize-function-boundaries --buffer-results-to-out-params=modify-public-functions=true -o %t.buf.mlir
// RUN: %dhir_opt %t.buf.mlir %config_4_cpu --mpi-impl=openmpi --linalg-to-dhir --std-to-dhir --dhir-to-mpi --skip-mpi-init --lower-to-llvm -o %t.legacy.mlir
// RUN: %dhir_opt %t.buf.mlir --pass-pipeline="builtin.module(dhir-attach-topology{config=%config_4_cpu mpi-impl=openmpi}, dhir-pipeline{linalg-to-dhir std-to-dhir dhir-to-mpi emit-mpi-init=false lower-to-llvm})" -o %t.pipeline.mlir
// RUN: diff %t.legacy.mlir %t.pipeline.mlir
// RUN: %dhir_opt %t.buf.mlir --dhir-attach-topology="config=%config_4_cpu mpi-impl=openmpi" --convert-linalg-to-dhir --dhir-parallelize-tasks --convert-linalg-to-loops --convert-std-to-dhir --dhir-pipeline="dhir-to-mpi emit-mpi-init=false lower-to-llvm" -o %t.passes.mlir
// RUN: diff %t.legacy.mlir %t.passes.mlir
// RUN: FileCheck %s --check-prefixes=LLVM,ROOT --input-file=%t.legacy.mlir --implicit-check-not=dhir_comm_allgather
// RUN: %dhir_opt %t.buf.mlir %config_4_cpu --mpi-impl=openmpi --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi --skip-mpi-init --lower-to-llvm -o %t.split.mlir
// RUN: FileCheck %s --check-prefixes=LLVM,SPLIT --input-file=%t.split.mlir
// RUN: FileCheck %s --check-prefix=NO_INIT --input-file=%t.legacy.mlir
// NO_INIT-NOT: MPI_Init

// The same with the other MPI implementation, MPI_Init emitted on request, and
// the stage flags in another order.
// RUN: %dhir_opt %t.buf.mlir %config_4_cpu --lower-to-llvm --dhir-to-mpi --std-to-dhir --linalg-to-dhir --mpi-impl=mpich --emit-mpi-init -o %t.legacy2.mlir
// RUN: %dhir_opt %t.buf.mlir --pass-pipeline="builtin.module(dhir-attach-topology{config=%config_4_cpu mpi-impl=mpich}, dhir-pipeline{linalg-to-dhir std-to-dhir dhir-to-mpi emit-mpi-init=true lower-to-llvm})" -o %t.pipeline2.mlir
// RUN: diff %t.legacy2.mlir %t.pipeline2.mlir
// RUN: FileCheck %s --check-prefix=INIT --input-file=%t.legacy2.mlir
// INIT: llvm.call @MPI_Init(

// Bufferization and DHIR's conversion in one invocation, also with
// dhir-bufferize inside --pass-pipeline as README.md and main.cc show it.
// RUN: %dhir_opt %s --dhir-bufferize --dhir-attach-topology="config=%config_4_cpu mpi-impl=openmpi" --dhir-pipeline="linalg-to-dhir std-to-dhir dhir-to-mpi lower-to-llvm" -o %t.flags.mlir
// RUN: %dhir_opt %s --pass-pipeline="builtin.module(dhir-bufferize, dhir-attach-topology{config=%config_4_cpu mpi-impl=openmpi}, dhir-pipeline{linalg-to-dhir std-to-dhir dhir-to-mpi lower-to-llvm})" -o %t.textual.mlir
// RUN: diff %t.flags.mlir %t.textual.mlir
// RUN: FileCheck %s --check-prefix=FREED --input-file=%t.textual.mlir
// FREED: llvm.func @mm(
// FREED: llvm.call @free
// RUN: %dhir_opt %s --one-shot-bufferize=bufferize-function-boundaries --buffer-results-to-out-params=modify-public-functions=true --dhir-attach-topology=config=%config_4_cpu --dhir-pipeline="linalg-to-dhir std-to-dhir" | FileCheck %s --check-prefix=TENSOR

// The original interface needs its config, and replaces the pass pipeline.
// RUN: not %dhir_opt %s --linalg-to-dhir 2>&1 | FileCheck %s --check-prefix=NO_CONFIG
// RUN: not %dhir_opt %s %config_4_cpu --linalg-to-dhir --canonicalize 2>&1 | FileCheck %s --check-prefix=MIXED
// RUN: not %dhir_opt %s --mpi-impl=openmpi 2>&1 | FileCheck %s --check-prefix=NO_CONFIG
// RUN: not %dhir_opt %s --skip-mpi-init 2>&1 | FileCheck %s --check-prefix=NO_CONFIG
// RUN: not %dhir_opt %s %config_4_cpu --canonicalize 2>&1 | FileCheck %s --check-prefix=MIXED
// RUN: not %dhir_opt %s %config_4_cpu --mpi-impl=intel 2>&1 | FileCheck %s --check-prefix=LEGACY_BAD_IMPL
// LEGACY_BAD_IMPL: error: invalid --mpi-impl value 'intel' (expected 'openmpi' or 'mpich')
// RUN: not %dhir_opt %s --dhir-attach-topology 2>&1 | FileCheck %s --check-prefix=NO_CONFIG
// RUN: not %dhir_opt %s --dhir-attach-topology="config=%config_4_cpu mpi-impl=intel" 2>&1 | FileCheck %s --check-prefix=ATTACH_BAD_IMPL

// --pass-pipeline is refused too, and --dump-pass-pipeline shows the stages.
// RUN: not %dhir_opt %s %config_4_cpu --linalg-to-dhir --pass-pipeline="builtin.module(cse)" 2>&1 | FileCheck %s --check-prefix=MIXED
// RUN: %dhir_opt %t.buf.mlir %config_4_cpu --linalg-to-dhir --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=DUMP

// DUMP-NOT: Pass Manager with 0 passes
// DUMP: Pass Manager with 4 passes
// DUMP: dhir-attach-topology
// DUMP: convert-linalg-to-dhir
// DUMP: dhir-parallelize-tasks
// DUMP: convert-linalg-to-loops

// A pass option's value written as a separate argument is not a config.
// RUN: not %dhir_opt %s --dhir-pipeline "linalg-to-dhir" 2>&1 | FileCheck %s --check-prefix=POSITIONAL
// POSITIONAL: error: no cluster config 'linalg-to-dhir' (the second positional argument is read as one; give pass options as --name=value)

// LLVM-DAG: llvm.func @MPI_Barrier(
// ROOT-DAG: llvm.func @dhir_comm_bcast(
// SPLIT-DAG: llvm.func @dhir_comm_allgather(
// LLVM: llvm.func @mm(

// TENSOR: dhir.target_devices
// TENSOR-NOT: tensor<
// TENSOR: "dhir.schedule"
// TENSOR: "dhir.task"
// TENSOR-NOT: tensor<

// MIXED: error: a cluster config argument and stage flags cannot be combined with --pass-pipeline or pass options
// NO_CONFIG: error: dhir-attach-topology needs a system config (config=, or dhir-opt <input> <config.json> [stage flags])
// ATTACH_BAD_IMPL: error: invalid mpi-impl 'intel' (expected 'openmpi' or 'mpich')

func.func @mm(%a: tensor<8x4xf32>, %b: tensor<4x6xf32>) -> tensor<8x6xf32> {
  %zero = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<8x6xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e : tensor<8x6xf32>) -> tensor<8x6xf32>
  %r = linalg.matmul ins(%a, %b : tensor<8x4xf32>, tensor<4x6xf32>) outs(%init : tensor<8x6xf32>) -> tensor<8x6xf32>
  return %r : tensor<8x6xf32>
}
