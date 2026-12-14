// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// A function that returns values is rejected: dhir.schedule has no results, so
// they would be lost.

// RUN: not %dhir_opt %s --split-input-file --convert-std-to-dhir 2>&1 | FileCheck %s
// RUN: not %dhir_opt %s %config_4_cpu --split-input-file --std-to-dhir 2>&1 | FileCheck %s

// CHECK: error: std-to-dhir cannot convert 'scalar', which returns values
func.func @scalar(%x: f32) -> f32 {
  return %x : f32
}

// -----

// CHECK: error: std-to-dhir cannot convert 'buffer', which returns values
func.func @buffer(%x: memref<4xf32>) -> memref<4xf32> {
  return %x : memref<4xf32>
}
