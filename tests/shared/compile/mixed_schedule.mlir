// REQUIRES: tier0
// RUN: %dhir_opt %s --convert-std-to-dhir -o %t.saved
// RUN: %dhir_opt %t.saved --convert-dhir-to-mpi | FileCheck %s --implicit-check-not=dhir.task --implicit-check-not=mpi.barrier
// RUN: %dhir_opt %s --convert-std-to-dhir --convert-dhir-to-mpi -o %t.direct
// RUN: %dhir_opt %t.saved --convert-dhir-to-mpi -o %t.reloaded
// RUN: diff %t.direct %t.reloaded

#n0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
#n1 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node1", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#n0, #n1]} {

  // Both forms in a loop, an intervening result-producing join, and a
  // scalar result that survives the zero-trip path and both arms.
  // CHECK-LABEL: func.func @mixed_loop
  // CHECK: %[[RES:.*]] = scf.for {{.*}} iter_args
  // CHECK: memref.store
  // CHECK: call @dhir_comm_bcast(
  // CHECK: %[[V:[0-9]+]] = scf.if {{.*}} -> (index)
  // CHECK: memref.load
  // CHECK: memref.store
  // CHECK: scf.yield
  // CHECK: } else {
  // CHECK: memref.store
  // CHECK: scf.yield
  // CHECK: scf.yield %[[V]] : index
  // CHECK: memref.store %[[RES]],
  // CHECK: mpi.barrier
  func.func @mixed_loop(%n: index, %flag: i1, %dst: memref<1xindex>) {
    %a = memref.alloc() : memref<1xindex>
    %b = memref.alloc() : memref<1xindex>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %r = scf.for %it = %c0 to %n step %c1 iter_args(%prev = %c0) -> (index) {
      %p = "dhir.task"(%a) <{target = #n0, localOutputs = array<i64: 0>, operandSegmentSizes = array<i32: 0, 1, 0, 0>, partitioned = false, outRanges = array<i64: 0, 1>}> ({
        memref.store %prev, %a[%c0] : memref<1xindex>
        "dhir.yield"() : () -> ()
      }) : (memref<1xindex>) -> !dhir.taskref
      %v = scf.if %flag -> (index) {
        %q = "dhir.task"(%a, %b, %b) <{target = #n1, shardGroup = 7 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 0>, outputPartitionDims = array<i64: 0>, outRanges = array<i64: 0, 1>}> ({
          scf.for %i = %c0 to %c1 step %c1 {
            %x = memref.load %a[%i] : memref<1xindex>
            memref.store %x, %b[%i] : memref<1xindex>
          }
          "dhir.yield"() : () -> ()
        }) {repId = 7 : i64} : (memref<1xindex>, memref<1xindex>, memref<1xindex>) -> !dhir.taskref
        scf.yield %it : index
      } else {
        %t = "dhir.task"(%b) <{target = #n0, operandSegmentSizes = array<i32: 0, 1, 0, 0>, partitioned = false, outRanges = array<i64: 0, 1>}> ({
          memref.store %prev, %b[%c0] : memref<1xindex>
          "dhir.yield"() : () -> ()
        }) : (memref<1xindex>) -> !dhir.taskref
        scf.yield %prev : index
      }
      scf.yield %v : index
    }
    memref.store %r, %dst[%c0] : memref<1xindex>
    memref.dealloc %a : memref<1xindex>
    memref.dealloc %b : memref<1xindex>
    return
  }
}
