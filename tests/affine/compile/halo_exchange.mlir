// REQUIRES: tier0
// DHIR-CATEGORY: stencil, halo exchange
// What the nodes send each other for loops that read rows next to a node's own: only these rows, and in a time loop
// nothing else until its end. runtime/halo_exchange.mlir runs the same kernels and checks the results.
// RUN: %dhir_opt %S/../runtime/halo_exchange.mlir %config_4_cpu --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge | FileCheck %s
// RUN: %dhir_opt %S/../runtime/halo_exchange.mlir %config_4_cpu --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi | FileCheck %s --check-prefix=MPI
// RUN: %dhir_opt %S/../runtime/halo_exchange.mlir %configs/system_config_1_cpu.json --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi | FileCheck %s --check-prefix=ONE

// One node sends nothing.
// ONE-NOT: dhir_comm_

// The nodes compute rows 1-5, 6-9, 10-13 and 14-17.
// CHECK-LABEL: scheduleName = "time_steps"
// CHECK-COUNT-4: deferredOutputs = array<i64: 0>
// CHECK: deferredOutputs = array<i64: 0>{{.*}} sendRows = array<i64: 0, 1, 5, 6>
// CHECK: deferredOutputs = array<i64: 0>{{.*}} sendRows = array<i64: 0, 0, 6, 7, 0, 2, 9, 10>
// CHECK: deferredOutputs = array<i64: 0>{{.*}} sendRows = array<i64: 0, 1, 10, 11, 0, 3, 13, 14>
// CHECK: deferredOutputs = array<i64: 0>{{.*}} sendRows = array<i64: 0, 2, 14, 15>

// The number of steps is an argument, so the exchange after the loop asks whether there was one.
// MPI-LABEL: func.func @time_steps
// MPI:         scf.for {{.*}} = {{.*}} to %[[STEPS:.*]] step
// MPI-NOT:     dhir_comm_{{(all)?}}gather
// MPI:         call @dhir_comm_send_rows
// MPI-NOT:     dhir_comm_
// MPI:         arith.cmpi slt, %{{.*}}, %[[STEPS]]
// MPI-NEXT:    scf.if
// MPI:           call @dhir_comm_gather
// MPI:           call @dhir_comm_allgather
// MPI-NOT:     dhir_comm_

// The nodes compute rows 7-9, 10-12, 13-14 and 15-16. Node 3 needs rows from 8 on, of all the others.
// CHECK-LABEL: scheduleName = "wide_halo"
// CHECK-COUNT-4: deferredOutputs = array<i64: 0>
// CHECK: sendRows = array<i64: 0, 1, 7, 10, 0, 2, 7, 10, 0, 3, 8, 10>
// CHECK: sendRows = array<i64: 0, 0, 10, 12, 0, 2, 10, 13, 0, 3, 10, 13>
// CHECK: sendRows = array<i64: 0, 1, 13, 15, 0, 3, 13, 15>
// CHECK: sendRows = array<i64: 0, 2, 15, 17>

// MPI-LABEL: func.func @wide_halo

// Each step ends with the exchange of rows. What the time loop wrote goes to every node after it, as the last loop
// needs other rows than a node wrote.
// MPI-LABEL: func.func @other_bounds
// MPI:         call @dhir_comm_gather
// MPI:         call @dhir_comm_send_rows
// MPI:         scf.for
// MPI-NOT:     dhir_comm_{{(all)?}}gather
// MPI:         call @dhir_comm_send_rows
// MPI:         call @dhir_comm_gather
// MPI:         call @dhir_comm_allgather

// Only %b, which one loop writes, waits for the last step.
// CHECK-LABEL: scheduleName = "two_writers"
// CHECK-COUNT-4: deferredOutputs = array<i64: 0>
// CHECK-NOT: deferredOutputs

// CHECK-LABEL: scheduleName = "private_buffer"
// CHECK-COUNT-4: localOutputs = array<i64: 0>
// CHECK-NOT: localOutputs
// MPI-LABEL: func.func @private_buffer
// MPI-NOT:     dhir_comm_{{(all)?}}gather
// MPI:         call @dhir_comm_send_rows
// MPI:         call @dhir_comm_gather
// MPI-NOT:     dhir_comm_

// CHECK-LABEL: scheduleName = "stencil_after"
// CHECK-COUNT-4: deferredOutputs = array<i64: 0>, {{.*}} needBroadcast = true
// CHECK: deferredOutputs = array<i64: 0>, {{.*}} sendRows = array<i64: 0, 1, 5, 6>

// MPI-LABEL: func.func @stencil_after

// Output 0 is %b, output 1 %d.
// CHECK-LABEL: scheduleName = "two_outputs"
// CHECK: broadcastOutputs = array<i64: 1>
// CHECK: broadcastOutputs = array<i64: 1>, {{.*}} sendRows = array<i64: 0, 0, 5, 7, 0, 2, 9, 10>
// CHECK: broadcastOutputs = array<i64: 1>, {{.*}} sendRows = array<i64: 0, 1, 10, 11, 0, 3, 13, 15>
// CHECK: broadcastOutputs = array<i64: 1>
// CHECK-NOT: sendRows
