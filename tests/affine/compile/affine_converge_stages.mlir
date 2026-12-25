// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// The lower-converge stage, through the original interface and through
// dhir-pipeline.

// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir --std-to-dhir --lower-replicate -o %t.kept.mlir
// RUN: FileCheck %s --check-prefix=KEPT --input-file=%t.kept.mlir

// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge -o %t.inlined.mlir
// RUN: %dhir_opt %s --dhir-attach-topology=config=%config_4_cpu --dhir-pipeline="affine-to-dhir std-to-dhir lower-replicate lower-converge" -o %t.inlined.pipeline.mlir
// RUN: diff %t.inlined.mlir %t.inlined.pipeline.mlir
// RUN: FileCheck %s --check-prefix=INLINED --input-file=%t.inlined.mlir

// KEPT: "dhir.converge"
// KEPT-NOT: needBroadcast = true

// The converge body is inlined, and the last replicate's tasks broadcast.
// INLINED-NOT: "dhir.converge"
// INLINED: needBroadcast = false
// INLINED: }) {repId = 1 : i64}
// INLINED: needBroadcast = false
// INLINED: }) {repId = 1 : i64}
// INLINED: needBroadcast = false
// INLINED: }) {repId = 1 : i64}
// INLINED: needBroadcast = false
// INLINED: }) {repId = 1 : i64}
// INLINED: needBroadcast = true
// INLINED: }) {repId = 2 : i64}
// INLINED: needBroadcast = true
// INLINED: }) {repId = 2 : i64}
// INLINED: needBroadcast = true
// INLINED: }) {repId = 2 : i64}
// INLINED: needBroadcast = true
// INLINED: }) {repId = 2 : i64}
// INLINED-NOT: "dhir.converge"

func.func @twice(%a: memref<8xf32>) {
  %one = arith.constant 1.0 : f32
  %two = arith.constant 2.0 : f32
  affine.for %t = 0 to 3 {
    affine.for %i = 0 to 8 {
      affine.store %one, %a[%i] : memref<8xf32>
    }
    affine.for %i = 0 to 8 {
      affine.store %two, %a[%i] : memref<8xf32>
    }
  }
  return
}
