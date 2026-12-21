// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// The affine-to-dhir and lower-replicate stages, through the original interface
// and through dhir-pipeline. Task operand lists come from pointer-keyed sets
// (insoutAnalysis), so their order can vary between runs; each loop nest reads
// one memref and writes another, so there is only one order and the diffs are
// stable.

// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir -o %t.replicate.mlir
// RUN: %dhir_opt %s --dhir-attach-topology=config=%config_4_cpu --dhir-pipeline=affine-to-dhir -o %t.replicate.pipeline.mlir
// RUN: diff %t.replicate.mlir %t.replicate.pipeline.mlir
// RUN: FileCheck %s --check-prefix=REPLICATE --input-file=%t.replicate.mlir

// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir --std-to-dhir --lower-replicate -o %t.tasks.mlir
// RUN: %dhir_opt %s --dhir-attach-topology=config=%config_4_cpu --dhir-pipeline="affine-to-dhir std-to-dhir lower-replicate" -o %t.tasks.pipeline.mlir
// RUN: diff %t.tasks.mlir %t.tasks.pipeline.mlir
// RUN: FileCheck %s --check-prefix=TASKS --input-file=%t.tasks.mlir

// REPLICATE-NOT: affine.for
// REPLICATE: "dhir.replicate"

// One task per node replaces the replicate.
// TASKS-NOT: "dhir.replicate"
// TASKS-COUNT-4: "dhir.task"
// TASKS-NOT: "dhir.replicate"
// TASKS-NOT: "dhir.task"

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
