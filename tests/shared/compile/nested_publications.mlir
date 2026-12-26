// REQUIRES: tier0
// RUN: %dhir_opt %s --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s --check-prefix=ALIAS
// RUN: sed '/^        %z = /,/repId = 2/d' %s > %t.single
// RUN: %dhir_opt %t.single --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s --check-prefix=LIFT
// RUN: sed 's/%u = %zero to %c2/%u = %zero to %limit/' %t.single > %t.dynamic
// RUN: %dhir_opt %t.dynamic --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s --check-prefix=TRIPS
// RUN: sed '/^      scf.for %u/i\      memref.store %val, %a[%zero, %one] : memref<3x2xi32>' %t.single > %t.serial
// RUN: %dhir_opt %t.serial --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s --check-prefix=SERIAL

// A second writer selects either the field or independent scratch.
// Its logical output has no unique base. The first group needs a full
// refresh, including the third row outside the two owners' intervals.
// ALIAS-LABEL: func.func @nested
// ALIAS-NOT: call @dhir_comm_bcast(
// ALIAS: scf.for
// ALIAS: call @dhir_comm_bcast(
// ALIAS: scf.for
// ALIAS-NOT: call @dhir_comm_allgather_rows(
// ALIAS: mpi.send(
// ALIAS: call @dhir_comm_bcast(
// ALIAS-NOT: call @dhir_comm_allgather_rows(
// ALIAS: return

// Removing the second writer permits one seed for both loops.
// LIFT-LABEL: func.func @nested
// LIFT: call @dhir_comm_bcast(
// LIFT-NOT: call @dhir_comm_bcast(
// LIFT: scf.for
// LIFT-NEXT: scf.for
// LIFT-NOT: call @dhir_comm_bcast(
// LIFT: call @dhir_comm_allgather_rows(
// LIFT-NOT: call @dhir_comm_bcast(
// LIFT: return

// A potentially empty inner loop must guard its own publication.
// TRIPS-LABEL: func.func @nested
// TRIPS-NOT: call @dhir_comm_bcast(
// TRIPS: scf.for
// TRIPS: %[[ACTIVE:.*]] = arith.cmpi slt, %{{.*}}, %arg3
// TRIPS: scf.if %[[ACTIVE]]
// TRIPS: call @dhir_comm_bcast(
// TRIPS: scf.for
// TRIPS-NOT: call @dhir_comm_bcast(
// TRIPS: call @dhir_comm_allgather_rows(

// A serial clobber in the outer loop must precede every seed.
// SERIAL-LABEL: func.func @nested
// SERIAL-NOT: call @dhir_comm_bcast(
// SERIAL: scf.for
// SERIAL: memref.store {{.*}}, %arg0
// SERIAL: call @dhir_comm_bcast(
// SERIAL: scf.for
// SERIAL-NOT: call @dhir_comm_bcast(
// SERIAL: call @dhir_comm_allgather_rows(

#n0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
#n1 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node1", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#n0, #n1]} {
  func.func @nested(%a: memref<3x2xi32>, %n: index, %flag: i1, %limit: index) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %val = arith.constant 7 : i32
    %scratch = memref.alloc() : memref<3x2xi32>
    %other = arith.select %flag, %a, %scratch : memref<3x2xi32>
    scf.for %t = %zero to %n step %one {
      scf.for %u = %zero to %c2 step %one {
        %x = "dhir.task"(%a, %a, %zero, %one) <{broadcastOutputs = array<i64: 0>, target = #n0, shardGroup = 1 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 2>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 0, 0>}> ({
          scf.for %i = %zero to %one step %one {
            memref.store %val, %a[%i, %u] : memref<3x2xi32>
          }
          "dhir.yield"() : () -> ()
        }) {repId = 1 : i64} : (memref<3x2xi32>, memref<3x2xi32>, index, index) -> !dhir.taskref
        %y = "dhir.task"(%a, %a, %one, %c2) <{target = #n1, shardGroup = 1 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 2>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 0, 0>}> ({
          scf.for %i = %one to %c2 step %one {
            memref.store %val, %a[%i, %u] : memref<3x2xi32>
          }
          "dhir.yield"() : () -> ()
        }) {repId = 1 : i64} : (memref<3x2xi32>, memref<3x2xi32>, index, index) -> !dhir.taskref
        %z = "dhir.task"(%other, %other) <{target = #n0, shardGroup = 2 : i64, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 0, 1>}> ({
          scf.for %i = %zero to %one step %one {
            memref.store %val, %other[%i, %zero] : memref<3x2xi32>
          }
          "dhir.yield"() : () -> ()
        }) {repId = 2 : i64} : (memref<3x2xi32>, memref<3x2xi32>) -> !dhir.taskref
      }
    }
    memref.dealloc %scratch : memref<3x2xi32>
    return
  }

  // The optional consumer appears first. The later unconditional consumer
  // already requires one private snapshot in the outer preheader.
  // ALIAS-LABEL: func.func @shared_input
  // ALIAS: memref.copy %arg0, %[[COPY:.*]] :
  // ALIAS: call @dhir_comm_bcast(
  // ALIAS: scf.for
  // ALIAS-NOT: memref.copy %arg0,
  // ALIAS: scf.for
  // ALIAS: memref.load %[[COPY]][
  // ALIAS-NOT: memref.dealloc %[[COPY]]
  // ALIAS-NOT: memref.copy %arg0,
  // ALIAS: memref.load %[[COPY]][
  // ALIAS: memref.dealloc %[[COPY]]
  func.func @shared_input(%a: memref<2xi32>, %n: index, %limit: index) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %out = memref.alloc() : memref<2xi32>
    scf.for %t = %zero to %n step %one {
      scf.for %optional = %zero to %limit step %one {
        %first = "dhir.task"(%a, %out, %out) <{target = #n1, shardGroup = 3 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 0, 1>}> ({
          scf.for %i = %zero to %one step %one {
            %v = memref.load %a[%i] : memref<2xi32>
            memref.store %v, %out[%i] : memref<2xi32>
          }
          "dhir.yield"() : () -> ()
        }) {repId = 3 : i64} : (memref<2xi32>, memref<2xi32>, memref<2xi32>) -> !dhir.taskref
      }
      %last = "dhir.task"(%a, %out, %out) <{target = #n1, shardGroup = 4 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 1, 2>}> ({
        scf.for %i = %one to %c2 step %one {
          %v = memref.load %a[%i] : memref<2xi32>
          memref.store %v, %out[%i] : memref<2xi32>
        }
        "dhir.yield"() : () -> ()
      }) {repId = 4 : i64} : (memref<2xi32>, memref<2xi32>, memref<2xi32>) -> !dhir.taskref
    }
    memref.dealloc %out : memref<2xi32>
    return
  }
}
