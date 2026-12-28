// REQUIRES: tier0
// DHIR-CATEGORY: gpu-kernels
// Reconstruct coverage from the checkpoint, including the predicated
// final tile. A stale overwrittenOutputs claim cannot suppress an upload.
// A complete store uses WRITE | OVERWRITE (6). Partial coverage or a load
// of the old output requires READ | WRITE (3), including on mapped replay.
// RUN: %dhir_opt %s --pass-pipeline='builtin.module(dhir-pipeline{std-to-dhir})' -o %t.mlir
// RUN: %dhir_opt %t.mlir --pass-pipeline='builtin.module(dhir-pipeline{dhir-to-mpi})' | FileCheck %s
// Change one conjunct after mapping. A structurally tiled band alone does
// not prove all five stores execute.
// RUN: %dhir_opt %t.mlir --dhir-map-gpu-tasks | sed 's/arith.constant true/arith.constant false/' | %dhir_opt --pass-pipeline='builtin.module(dhir-pipeline{dhir-to-mpi})' | FileCheck %s --check-prefix=MASK

#node = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 1 : i32, "gpu_arch" = ["sm_75"], "gpu_id" = [0 : i32]>
module attributes {dhir.target_devices = [#node]} {
  // CHECK-LABEL: func.func @full(
  // CHECK: call @dhir_gpu_task_uses({{.*}}, %c6_i32{{[_0-9]*}})
  // CHECK-NOT: call @dhir_gpu_task_uses(
  // CHECK: call @dhir_gpu_acquire(%c0_i32
  // CHECK: %[[DEV:.*]] = memref.reinterpret_cast {{.*}} to memref<5xi32>
  // CHECK: gpu.launch_func {{.*}}%[[DEV]] : memref<5xi32>
  // CHECK-NEXT: call @dhir_gpu_task_done()
  // CHECK: call @dhir_gpu_sync_host()
  // MASK-LABEL: func.func @full(
  // MASK: call @dhir_gpu_task_uses({{.*}}, %c3_i32{{[_0-9]*}})
  // MASK-NOT: call @dhir_gpu_task_uses(
  // MASK: call @dhir_gpu_acquire(%c0_i32
  // MASK: %[[DEV:.*]] = memref.reinterpret_cast {{.*}} to memref<5xi32>
  // MASK: gpu.launch_func {{.*}}%[[DEV]] : memref<5xi32>
  // MASK-NEXT: call @dhir_gpu_task_done()
  // MASK: call @dhir_gpu_sync_host()
  func.func @full(%x: memref<5xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c5 = arith.constant 5 : index
    %one = arith.constant 1 : i32
    %t = "dhir.task"(%x) <{operandSegmentSizes = array<i32: 0, 1, 0, 0>, outRanges = array<i64: 0, 5>, target = #node, partitioned = false}> ({
    ^bb0(%a: memref<5xi32>):
      scf.parallel (%i) = (%c0) to (%c5) step (%c1) {
        memref.store %one, %a[%i] : memref<5xi32>
        scf.reduce
      }
      "dhir.yield"() : () -> ()
    }) : (memref<5xi32>) -> !dhir.taskref
    return
  }

  // CHECK-LABEL: func.func @hole(
  // CHECK: call @dhir_gpu_task_uses({{.*}}, %c3_i32{{[_0-9]*}})
  // CHECK-NOT: call @dhir_gpu_task_uses(
  // CHECK: call @dhir_gpu_acquire(%c0_i32
  // CHECK: %[[DEV:.*]] = memref.reinterpret_cast {{.*}} to memref<5xi32>
  // CHECK: gpu.launch_func {{.*}}%[[DEV]] : memref<5xi32>
  // CHECK-NEXT: call @dhir_gpu_task_done()
  // CHECK: call @dhir_gpu_sync_host()
  func.func @hole(%x: memref<5xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %one = arith.constant 1 : i32
    %t = "dhir.task"(%x) <{operandSegmentSizes = array<i32: 0, 1, 0, 0>, outRanges = array<i64: 0, 5>, target = #node, partitioned = false, overwrittenOutputs = array<i64: 0>}> ({
      scf.parallel (%i) = (%c0) to (%c4) step (%c1) {
        memref.store %one, %x[%i] : memref<5xi32>
        scf.reduce
      }
      "dhir.yield"() : () -> ()
    }) : (memref<5xi32>) -> !dhir.taskref
    return
  }

  // CHECK-LABEL: func.func @update(
  // CHECK: call @dhir_gpu_task_uses({{.*}}, %c3_i32{{[_0-9]*}})
  // CHECK-NOT: call @dhir_gpu_task_uses(
  // CHECK: call @dhir_gpu_acquire(%c0_i32
  // CHECK: %[[DEV:.*]] = memref.reinterpret_cast {{.*}} to memref<5xi32>
  // CHECK: gpu.launch_func {{.*}}%[[DEV]] : memref<5xi32>
  // CHECK-NEXT: call @dhir_gpu_task_done()
  // CHECK: call @dhir_gpu_sync_host()
  func.func @update(%x: memref<5xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c5 = arith.constant 5 : index
    %one = arith.constant 1 : i32
    %t = "dhir.task"(%x) <{operandSegmentSizes = array<i32: 0, 1, 0, 0>, outRanges = array<i64: 0, 5>, target = #node, partitioned = false, overwrittenOutputs = array<i64: 0>}> ({
    ^bb0(%a: memref<5xi32>):
      scf.parallel (%i) = (%c0) to (%c5) step (%c1) {
        %old = memref.load %a[%i] : memref<5xi32>
        %new = arith.addi %old, %one : i32
        memref.store %new, %a[%i] : memref<5xi32>
        scf.reduce
      }
      "dhir.yield"() : () -> ()
    }) : (memref<5xi32>) -> !dhir.taskref
    return
  }
}
