// REQUIRES: tier0
// DHIR-CATEGORY: gather, then broadcast
// Which loops' results lower-replicate marks for a broadcast: exactly those of which something later may need any row on
// any node. Where the compiler knows which rows a node needs of another one's, only these are sent (sendRows; see
// halo_exchange.mlir). runtime/broadcast.mlir runs the same kernels and checks the results.
// RUN: %dhir_opt %S/../runtime/broadcast.mlir %config_4_cpu --affine-to-dhir --std-to-dhir --lower-replicate | FileCheck %s
// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir --std-to-dhir --lower-replicate | FileCheck %s --check-prefix=OWN
// RUN: %dhir_opt %S/../runtime/run_time_bounds.mlir %config_4_cpu --affine-to-dhir --std-to-dhir --lower-replicate | FileCheck %s --check-prefix=RUNTIME

// CHECK-LABEL: scheduleName = "shifted_range"
// CHECK-NOT: needBroadcast = true
// CHECK: sendRows = array<i64: 0, 0, 6, 7>
// CHECK: sendRows = array<i64: 0, 0, 7, 8, 0, 1, 8, 10>
// CHECK: sendRows = array<i64: 0, 2, 10, 12>
// CHECK-NOT: sendRows
// CHECK-LABEL: scheduleName = "serial_between"
// CHECK-COUNT-4: needBroadcast = true
// CHECK-COUNT-4: needBroadcast = false
// CHECK-LABEL: scheduleName = "second_reader"
// CHECK-COUNT-4: needBroadcast = true
// CHECK-COUNT-4: needBroadcast = false
// CHECK-COUNT-4: needBroadcast = false
// CHECK-LABEL: scheduleName = "in_place"
// CHECK-NOT: needBroadcast = true
// CHECK: sendRows = array<i64: 0, 0, 6, 7>
// CHECK: sendRows = array<i64: 0, 0, 7, 8, 0, 1, 8, 10>
// CHECK: sendRows = array<i64: 0, 2, 10, 12>
// CHECK-NOT: sendRows
// CHECK-LABEL: scheduleName = "part_of_row"
// CHECK-NOT: needBroadcast = true
// CHECK: sendRows = array<i64: 0, 0, 6, 7>
// CHECK: sendRows = array<i64: 0, 0, 7, 8, 0, 1, 8, 10>
// CHECK: sendRows = array<i64: 0, 2, 10, 12>
// CHECK-NOT: sendRows
// CHECK-LABEL: scheduleName = "next_row"
// CHECK-NOT: needBroadcast = true
// CHECK: sendRows = array<i64: 0, 0, 4, 5>
// CHECK: sendRows = array<i64: 0, 1, 7, 8>
// CHECK: sendRows = array<i64: 0, 2, 10, 11>
// CHECK-NOT: sendRows
// CHECK-LABEL: scheduleName = "next_iteration"
// CHECK-NOT: needBroadcast = true
// CHECK-COUNT-4: deferredOutputs = array<i64: 0>
// CHECK: sendRows = array<i64: 0, 1, 4, 5>
// CHECK: sendRows = array<i64: 0, 0, 5, 6, 0, 2, 7, 8>
// CHECK: sendRows = array<i64: 0, 1, 8, 9, 0, 3, 10, 11>
// CHECK: sendRows = array<i64: 0, 2, 11, 12>
// CHECK-COUNT-4: deferredOutputs = array<i64: 0>
// CHECK-LABEL: scheduleName = "through_select"
// CHECK-COUNT-4: needBroadcast = true
// CHECK-COUNT-4: needBroadcast = false
// CHECK-LABEL: scheduleName = "through_if"
// CHECK-COUNT-4: needBroadcast = true
// CHECK-COUNT-4: needBroadcast = false
// CHECK-LABEL: scheduleName = "through_iter_arg"
// CHECK-COUNT-4: needBroadcast = true
// CHECK-COUNT-4: needBroadcast = false
// CHECK-LABEL: scheduleName = "through_call"
// CHECK-COUNT-4: needBroadcast = true
// CHECK-COUNT-4: needBroadcast = false
// CHECK-LABEL: scheduleName = "through_pointer"
// CHECK-COUNT-4: needBroadcast = true
// CHECK-COUNT-4: needBroadcast = false

// Bounds that are the same value outside any loop give two loops the same rows; two arguments, or a value computed in the
// time loop, which is another one in its next iteration, do not.
// RUNTIME-LABEL: scheduleName = "size_argument"
// RUNTIME-COUNT-4: needBroadcast = false
// RUNTIME-COUNT-4: needBroadcast = true
// RUNTIME-COUNT-4: needBroadcast = false
// RUNTIME-LABEL: scheduleName = "two_sizes"
// RUNTIME-COUNT-4: needBroadcast = true
// RUNTIME-COUNT-4: needBroadcast = false
// RUNTIME-LABEL: scheduleName = "own_rows_change"
// RUNTIME-COUNT-4: needBroadcast = true
// RUNTIME-COUNT-4: needBroadcast = false

// OWN-LABEL: scheduleName = "own_rows"
// OWN-NOT: needBroadcast = true
// OWN-COUNT-12: needBroadcast = false
// OWN-NOT: needBroadcast = true
// Both later loops use only rows their own node computed, so nothing is broadcast.
func.func @own_rows(%a: memref<16x4xf32>, %b: memref<16x4xf32>, %c: memref<16x4xf32>) {
  affine.for %i = 0 to 16 {
    affine.for %j = 0 to 4 {
      %x = affine.load %a[%i, %j] : memref<16x4xf32>
      affine.store %x, %b[%i, %j] : memref<16x4xf32>
    }
  }
  affine.for %i = 0 to 16 {
    affine.for %j = 0 to 4 {
      %x = affine.load %b[%i, %j] : memref<16x4xf32>
      %y = arith.addf %x, %x : f32
      affine.store %y, %b[%i, %j] : memref<16x4xf32>
    }
  }
  affine.for %i = 0 to 16 {
    affine.for %j = 0 to 4 {
      %x = affine.load %b[%i, %j] : memref<16x4xf32>
      affine.store %x, %c[%i, %j] : memref<16x4xf32>
    }
  }
  return
}
