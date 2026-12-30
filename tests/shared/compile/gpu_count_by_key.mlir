// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// convert-dhir-to-mpi finds a task's GPUs by the "gpu_count" key, whatever the
// order of its target's entries: only the GPU node's task writes device memory. Neither spec has "gpu_count" fifth; the fifth entry is an
// integer, positive in the CPU node's spec and zero in the GPU node's.
// RUN: %dhir_opt %s --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s

#cpu_node = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "cores" = 4 : i32, "gpu_count" = 0 : i32>
#gpu_node = #dlti.target_device_spec<"gpu_count" = 1 : i32, "node_id" = "node1", "arch" = "x86_64", "cost" = 1.0 : f32, "cores" = 0 : i32, "gpu_arch" = ["sm_61"]>

// CHECK-LABEL: func.func @two_nodes(
// CHECK-DAG:     %[[S0:.*]] = memref.subview %arg0[0] [2] [1]
// CHECK-DAG:     %[[S1:.*]] = memref.subview %arg0[2] [2] [1]
// The CPU node's task writes its rows directly.
// CHECK:         scf.if
// CHECK-NOT:       @dhir_gpu_{{task|acquire}}
// CHECK:           memref.store {{.*}}, %[[S0]]
// CHECK-NOT:       {{@dhir_gpu_|gpu\.}}
// CHECK:         }
// The GPU node's task writes them through a device buffer. The loop
// covers both elements without reading either one, so no upload is owed.
// CHECK:         scf.if
// CHECK-NEXT:      memref.extract_aligned_pointer_as_index %[[S1]]
// CHECK:           func.call @dhir_gpu_task_uses({{.*}}, %c6_i32{{[_0-9]*}})
// CHECK:           func.call @dhir_gpu_acquire(
// CHECK:           %[[DEV:.*]] = memref.reinterpret_cast {{.*}} to memref<2xf32>
// CHECK:           memref.store {{.*}}, %[[DEV]]
// CHECK:           func.call @dhir_gpu_task_done()
// CHECK-NEXT:    }
// CHECK:         call @dhir_comm_gather(
// CHECK-NEXT:    call @dhir_gpu_sync_host()
// CHECK-NEXT:    mpi.barrier
module attributes {dhir.target_devices = [#cpu_node, #gpu_node]} {
  func.func @two_nodes(%o: memref<4xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %one = arith.constant 1.0 : f32
    %s0 = memref.subview %o[0] [2] [1] : memref<4xf32> to memref<2xf32, strided<[1]>>
    %t0 = "dhir.task"(%s0, %o) <{operandSegmentSizes = array<i32: 0, 1, 1, 0>, outRanges = array<i64: 0, 2>, target = #cpu_node}> ({
    ^bb0(%a: memref<2xf32, strided<[1]>>):
      scf.for %i = %c0 to %c2 step %c1 {
        memref.store %one, %s0[%i] : memref<2xf32, strided<[1]>>
      }
      "dhir.yield"() : () -> ()
    }) {name = "0", needBroadcast = false, partitioned = true, repId = 1 : i64} : (memref<2xf32, strided<[1]>>, memref<4xf32>) -> !dhir.taskref
    %s1 = memref.subview %o[2] [2] [1] : memref<4xf32> to memref<2xf32, strided<[1], offset: 2>>
    %t1 = "dhir.task"(%s1, %o) <{operandSegmentSizes = array<i32: 0, 1, 1, 0>, outRanges = array<i64: 2, 4>, target = #gpu_node}> ({
    ^bb0(%a: memref<2xf32, strided<[1], offset: 2>>):
      scf.for %i = %c0 to %c2 step %c1 {
        memref.store %one, %s1[%i] : memref<2xf32, strided<[1], offset: 2>>
      }
      "dhir.yield"() : () -> ()
    }) {name = "1", needBroadcast = false, partitioned = true, repId = 1 : i64} : (memref<2xf32, strided<[1], offset: 2>>, memref<4xf32>) -> !dhir.taskref
    return
  }
}
