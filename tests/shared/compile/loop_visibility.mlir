// REQUIRES: tier0
// RUN: %dhir_opt %s --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s
// RUN: %dhir_opt %s --convert-std-to-dhir --convert-dhir-to-mpi=print-ownership -o /dev/null 2>&1 | FileCheck %s --check-prefix=PLAN

// Give the backedge a third, untouched cell. An allgather of just the two
// owners cannot implement a whole-field refresh. The full mixed sibling
// remains eligible in the unmodified schedule above.
// RUN: sed '/^  func.func @backedge/,/^  }/s/memref<2xi32>/memref<3xi32>/g' %s > %t.partial
// RUN: %dhir_opt %t.partial --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s --check-prefix=TAIL
// TAIL-LABEL: func.func @backedge
// TAIL-NOT: call @dhir_comm_allgather_rows(
// TAIL: mpi.send(
// TAIL: call @dhir_comm_bcast(
// TAIL-NOT: call @dhir_comm_allgather_rows(
// TAIL: return

#n0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
#n1 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node1", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#n0, #n1]} {
  // A stale deferSync must not move a gather past the free.
  // CHECK-LABEL: func.func @released
  // CHECK: scf.for
  // CHECK: call @dhir_comm_allgather_rows(
  // CHECK: memref.dealloc
  // CHECK-NOT: mpi.send
  // CHECK: return
  func.func @released() {
    %a = memref.alloc() : memref<2xi32>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %seven = arith.constant 7 : i32
    scf.for %t = %c0 to %c1 step %c1 {
      %task0 = "dhir.task"(%a, %a) <{deferSync, target = #n0, shardGroup = 1 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 0, 1>}> ({
        scf.for %i = %c0 to %c1 step %c1 {
          memref.store %seven, %a[%i] : memref<2xi32>
        }
        "dhir.yield"() : () -> ()
      }) {repId = 1 : i64} : (memref<2xi32>, memref<2xi32>) -> !dhir.taskref
      %task1 = "dhir.task"(%a, %a) <{deferSync, target = #n1, shardGroup = 1 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 1, 2>}> ({
        scf.for %i = %c1 to %c2 step %c1 {
          memref.store %seven, %a[%i] : memref<2xi32>
        }
        "dhir.yield"() : () -> ()
      }) {repId = 1 : i64} : (memref<2xi32>, memref<2xi32>) -> !dhir.taskref
      memref.dealloc %a : memref<2xi32>
    }
    return
  }

  // The second task observes its own group's first iteration. Its load
  // and node zero's store are mutually exclusive within an iteration.
  // CHECK-LABEL: func.func @backedge
  // CHECK: scf.for
  // CHECK: memref.load
  // CHECK: call @dhir_comm_allgather_rows(
  // CHECK-NEXT: memref.dealloc
  // CHECK-NEXT: }
  func.func @backedge(%a: memref<2xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %seven = arith.constant 7 : i32
    %zero = arith.constant 0 : i32
    memref.store %zero, %a[%c0] : memref<2xi32>
    memref.store %zero, %a[%c1] : memref<2xi32>
    scf.for %t = %c0 to %c2 step %c1 {
      %task0 = "dhir.task"(%a, %a) <{target = #n0, shardGroup = 2 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 0, 1>}> ({
        scf.for %i = %c0 to %c1 step %c1 {
          %pred = arith.cmpi eq, %t, %c0 : index
          scf.if %pred {
            memref.store %seven, %a[%i] : memref<2xi32>
          }
        }
        "dhir.yield"() : () -> ()
      }) {repId = 2 : i64} : (memref<2xi32>, memref<2xi32>) -> !dhir.taskref
      %task1 = "dhir.task"(%a, %a) <{target = #n1, shardGroup = 2 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 1, 2>}> ({
        scf.for %i = %c1 to %c2 step %c1 {
          %pred = arith.cmpi eq, %t, %c1 : index
          scf.if %pred {
            %v = memref.load %a[%c0] : memref<2xi32>
            memref.store %v, %a[%i] : memref<2xi32>
          }
        }
        "dhir.yield"() : () -> ()
      }) {repId = 2 : i64} : (memref<2xi32>, memref<2xi32>) -> !dhir.taskref
    }
    return
  }

  // Only node zero requests an immediate broadcast of A. Both owners
  // must contribute before it. B is independent and can wait until exit.
  // CHECK-LABEL: func.func @mixed
  // CHECK: %[[ACTIVE:.*]] = arith.cmpi slt
  // CHECK: scf.for
  // CHECK: call @dhir_comm_allgather_rows(
  // CHECK-NOT: call @dhir_comm_allgather_rows(
  // CHECK: scf.if %[[ACTIVE]]
  // CHECK: mpi.send
  // CHECK: return
  // PLAN-COUNT-2: version=3 out=0 {{.*}}placement=inline action=allgather
  // PLAN-COUNT-2: version=3 out=1 {{.*}}placement=inline action=defer
  // PLAN-COUNT-2: version=3 out=1 {{.*}}placement=exit action=gather
  func.func @mixed(%b: memref<2xi32>, %trips: index) {
    %a = memref.alloc() : memref<2xi32>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %seven = arith.constant 7 : i32
    scf.for %t = %c0 to %trips step %c1 {
      %task0 = "dhir.task"(%a, %b, %a, %b) <{broadcastOutputs = array<i64: 0>, target = #n0, shardGroup = 3 : i64, operandSegmentSizes = array<i32: 0, 2, 2, 0>, outputPartitionDims = array<i64: 0, 0>, outRanges = array<i64: 0, 1>}> ({
        scf.for %i = %c0 to %c1 step %c1 {
          memref.store %seven, %a[%i] : memref<2xi32>
          memref.store %seven, %b[%i] : memref<2xi32>
        }
        "dhir.yield"() : () -> ()
      }) {repId = 3 : i64} : (memref<2xi32>, memref<2xi32>, memref<2xi32>, memref<2xi32>) -> !dhir.taskref
      %task1 = "dhir.task"(%a, %b, %a, %b) <{target = #n1, shardGroup = 3 : i64, operandSegmentSizes = array<i32: 0, 2, 2, 0>, outputPartitionDims = array<i64: 0, 0>, outRanges = array<i64: 1, 2>}> ({
        scf.for %i = %c1 to %c2 step %c1 {
          memref.store %seven, %a[%i] : memref<2xi32>
          memref.store %seven, %b[%i] : memref<2xi32>
        }
        "dhir.yield"() : () -> ()
      }) {repId = 3 : i64} : (memref<2xi32>, memref<2xi32>, memref<2xi32>, memref<2xi32>) -> !dhir.taskref
    }
    memref.dealloc %a : memref<2xi32>
    return
  }
}
