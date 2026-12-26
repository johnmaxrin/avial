// REQUIRES: tier0
// DHIR-CATEGORY: gather, then broadcast
// Check actual transfers after checkpoint reload. Inferred demand must not
// become an explicit broadcast in the task checkpoint.
// RUN: %dhir_opt %S/../runtime/broadcast.mlir %config_4_cpu --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge -o %t.tasks
// RUN: FileCheck %s --check-prefix=TASKS --implicit-check-not=dhir.refreshHint --implicit-check-not="needBroadcast = true" --input-file=%t.tasks
// RUN: %dhir_opt %t.tasks %config_4_cpu --dhir-to-mpi | FileCheck %s
// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir --std-to-dhir --lower-replicate --dhir-to-mpi | FileCheck %s --check-prefix=OWN
// RUN: %dhir_opt %S/../runtime/run_time_bounds.mlir %config_4_cpu --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi | FileCheck %s --check-prefix=RUNTIME

// TASKS-LABEL: scheduleName = "shifted_range"
// TASKS-COUNT-8: needBroadcast = false
// TASKS-LABEL: scheduleName = "next_iteration"
// TASKS-COUNT-12: needBroadcast = false
// CHECK-LABEL: func.func @shifted_range
// CHECK: call @dhir_comm_allgather(
// CHECK-LABEL: func.func @serial_between
// CHECK: call @dhir_comm_allgather(
// CHECK-LABEL: func.func @second_reader
// CHECK: call @dhir_comm_allgather(
// CHECK-LABEL: func.func @in_place
// CHECK: call @dhir_comm_allgather(
// CHECK-LABEL: func.func @part_of_row
// CHECK: call @dhir_comm_allgather(
// CHECK-LABEL: func.func @next_row
// CHECK: call @dhir_comm_allgather(
// CHECK-LABEL: func.func @next_iteration
// CHECK: mpi.send(

// Both possible underlying descriptors are known and covered by the vote.
// CHECK-LABEL: func.func @through_select
// CHECK: call @dhir_comm_allgather(
// CHECK: arith.select
// CHECK-LABEL: func.func @through_if
// CHECK: call @dhir_comm_allgather(
// CHECK: scf.if

// Opaque serial readers keep preceding producers ordered. The independent
// loop after the call still distributes.
// TASKS-LABEL: func.func @through_iter_arg
// TASKS-NOT: "dhir.task"
// TASKS: iter_args
// TASKS-LABEL: scheduleName = "through_call"
// TASKS-NOT: "dhir.task"
// TASKS: call @first_doubled
// TASKS-COUNT-4: "dhir.task"
// TASKS-LABEL: func.func @through_pointer
// TASKS-NOT: "dhir.task"
// TASKS: llvm.load

// Dynamic slices without a disjointness proof require delivery, including
// when the same loop sees changing bounds on the backedge.
// RUNTIME-LABEL: func.func @size_argument
// RUNTIME: call @dhir_comm_bcast(
// RUNTIME-LABEL: func.func @two_sizes
// RUNTIME: call @dhir_comm_bcast(
// RUNTIME-LABEL: func.func @own_rows_change
// RUNTIME: call @dhir_comm_bcast(

// OWN-LABEL: func.func @own_rows
// OWN-NOT: call @dhir_comm_allgather(
// OWN-NOT: call @dhir_comm_bcast(
// The first version of b is entirely replaced by its owners. Only final
// b and c need gathering.
// OWN-COUNT-2: call @dhir_comm_gather(
// OWN-NOT: call @dhir_comm_gather(
// OWN-NOT: call @dhir_comm_allgather(
// OWN-NOT: call @dhir_comm_bcast(
// Both later loops use only rows their own node computed, so nothing is broadcast.
func.func @own_rows(%a: memref<16x4xf32> {dhir.replicated}, %b: memref<16x4xf32>, %c: memref<16x4xf32>) {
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
// OWN-LABEL: func.func @one_of_two
// OWN: call @dhir_comm_gather(
// OWN: call @dhir_comm_allgather(
// OWN-NOT: call @dhir_comm_allgather(
// OWN: call @dhir_comm_gather(
// OWN-NOT: call @dhir_comm_allgather(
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
