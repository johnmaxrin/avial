// REQUIRES: tier0
// DHIR-CATEGORY: gather, then broadcast
// Which loops' results lower-replicate marks for a broadcast: exactly those that something later needs on a node that
// did not compute them. runtime/broadcast.mlir runs the same kernels and checks the results.
// RUN: %dhir_opt %S/../runtime/broadcast.mlir %config_4_cpu --affine-to-dhir --std-to-dhir --lower-replicate | FileCheck %s
// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir --std-to-dhir --lower-replicate | FileCheck %s --check-prefix=OWN
// RUN: %dhir_opt %S/../runtime/run_time_bounds.mlir %config_4_cpu --affine-to-dhir --std-to-dhir --lower-replicate | FileCheck %s --check-prefix=RUNTIME

// CHECK-LABEL: scheduleName = "shifted_range"
// CHECK-COUNT-4: needBroadcast = true
// CHECK-COUNT-4: needBroadcast = false
// CHECK-LABEL: scheduleName = "serial_between"
// CHECK-COUNT-4: needBroadcast = true
// CHECK-COUNT-4: needBroadcast = false
// CHECK-LABEL: scheduleName = "second_reader"
// CHECK-COUNT-4: needBroadcast = true
// CHECK-COUNT-4: needBroadcast = false
// CHECK-COUNT-4: needBroadcast = false
// CHECK-LABEL: scheduleName = "in_place"
// CHECK-COUNT-4: needBroadcast = true
// CHECK-COUNT-4: needBroadcast = false
// CHECK-LABEL: scheduleName = "part_of_row"
// CHECK-COUNT-4: needBroadcast = true
// CHECK-COUNT-4: needBroadcast = false
// CHECK-LABEL: scheduleName = "next_row"
// CHECK-COUNT-4: needBroadcast = true
// CHECK-COUNT-4: needBroadcast = false
// CHECK-LABEL: scheduleName = "next_iteration"
// Advanced loop-carried visibility is decided on the scheduled tasks.
// CHECK-NOT: dhir.refreshHint
// CHECK-COUNT-12: needBroadcast = false
// The first writers still publish for the serial readers. The last loops
// capture scalar loads through ambiguous views, loop results or raw pointers.
// They stay ordered unless the actual snapshot can be delivered.
// CHECK-LABEL: scheduleName = "through_select"
// CHECK-COUNT-4: needBroadcast = true
// CHECK: arith.select
// CHECK: scf.for
// CHECK-NOT: "dhir.task"
// CHECK-LABEL: scheduleName = "through_if"
// CHECK-COUNT-4: needBroadcast = true
// CHECK: scf.if
// CHECK: scf.for
// CHECK-NOT: "dhir.task"
// CHECK-LABEL: scheduleName = "through_iter_arg"
// CHECK-COUNT-4: needBroadcast = true
// CHECK: iter_args
// CHECK: scf.for
// CHECK-NOT: "dhir.task"
// CHECK-LABEL: scheduleName = "through_call"
// CHECK-COUNT-4: needBroadcast = true
// CHECK-COUNT-4: needBroadcast = false
// CHECK-LABEL: scheduleName = "through_pointer"
// CHECK-COUNT-4: needBroadcast = true
// CHECK: llvm.load
// CHECK: scf.for
// CHECK-NOT: "dhir.task"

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

// One cross-owner reader must not force publication of its sibling output.
// OWN-LABEL: scheduleName = "one_of_two"
// OWN-COUNT-4: broadcastOutputs = array<i64: 1>{{.*}}needBroadcast = false
// OWN-NOT: needBroadcast = true
func.func @one_of_two(%a: memref<16xi32>, %b: memref<16xi32>, %out: memref<16xi32>) {
  %v = arith.constant 7 : i32
  affine.for %i = 0 to 16 {
    affine.store %v, %a[%i] : memref<16xi32>
    affine.store %v, %b[%i] : memref<16xi32>
  }
  affine.for %i = 0 to 16 {
    %x = affine.load %b[15 - %i] : memref<16xi32>
    affine.store %x, %out[%i] : memref<16xi32>
  }
  return
}
