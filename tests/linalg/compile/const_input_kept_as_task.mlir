// REQUIRES: tier0
// DHIR-CATEGORY: partitioning
// Whatever it costs, an op that reads a constant global runs on every rank when it reads
// nothing else, is outside loops, and writes a buffer the function allocates
// (const_input_replicated.mlir). Each of these breaks one of those conditions,
// so it is turned into tasks as before: computing it on every rank would read
// data that only the owning rank holds, or write a result that is not gathered.
// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --distribute-min-work=0 | FileCheck %s

memref.global "private" constant @w : memref<6x4xf32> = dense<1.0>

// One input is a function argument.
// CHECK-LABEL: func.func @mixed_inputs(
// CHECK:         "dhir.task"(
// CHECK:         arith.addf
func.func @mixed_inputs(%x: memref<6x4xf32>, %out: memref<6x4xf32>) {
  %w = memref.get_global @w : memref<6x4xf32>
  %s = memref.alloc() : memref<6x4xf32>
  linalg.add ins(%w, %x : memref<6x4xf32>, memref<6x4xf32>) outs(%s : memref<6x4xf32>)
  memref.copy %s, %out : memref<6x4xf32> to memref<6x4xf32>
  memref.dealloc %s : memref<6x4xf32>
  return
}

// The op is inside a loop.
// CHECK-LABEL: func.func @in_loop(
// CHECK:         scf.for
// CHECK:           "dhir.task"(
func.func @in_loop(%out: memref<4x6xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %w = memref.get_global @w : memref<6x4xf32>
  %t = memref.alloc() : memref<4x6xf32>
  scf.for %i = %c0 to %c2 step %c1 {
    linalg.transpose ins(%w : memref<6x4xf32>) outs(%t : memref<4x6xf32>) permutation = [1, 0]
  }
  memref.copy %t, %out : memref<4x6xf32> to memref<4x6xf32>
  memref.dealloc %t : memref<4x6xf32>
  return
}

// The output is a function argument.
// CHECK-LABEL: func.func @output_arg(
// CHECK:         "dhir.task"(
func.func @output_arg(%out: memref<4x6xf32>) {
  %w = memref.get_global @w : memref<6x4xf32>
  linalg.transpose ins(%w : memref<6x4xf32>) outs(%out : memref<4x6xf32>) permutation = [1, 0]
  return
}
