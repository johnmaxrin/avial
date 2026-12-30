// REQUIRES: tier0
// DHIR-CATEGORY: gpu-kernels
// RUN: split-file %s %t
// RUN: not %dhir_opt %t/gapped.mlir %config_1_gpu --linalg-to-dhir --std-to-dhir --dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=GAPPED
// GAPPED: GPU host byte span overflows int64
// RUN: not %dhir_opt %t/huge.mlir --convert-std-to-dhir --convert-dhir-to-mpi -o /dev/null 2>&1 | FileCheck %s --check-prefix=SIZE
// RUN: %dhir_opt %t/dynamic.mlir --pass-pipeline='builtin.module(dhir-pipeline{std-to-dhir dhir-to-mpi print-ownership})' 2>&1 | FileCheck %s
// SIZE: GPU staging size overflows int64
// CHECK: device node=0 guard=rank-and-nonempty
// CHECK: binding=0 type=memref<?xi32> host=direct
// CHECK-LABEL: func.func @dynamic(
// CHECK: scf.if
// CHECK: arith.mului_extended
// CHECK: cf.assert {{.*}}, "invalid GPU staging extent"
// CHECK: call @dhir_gpu_task_uses({{.*}}, %c6_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_acquire(%c0_i32
// CHECK: %[[EXTENT:.*]] = memref.dim %arg0
// CHECK: %[[D:.*]] = memref.reinterpret_cast {{.*}} to offset: [0], sizes: [%[[EXTENT]]], strides: [1]
// CHECK: gpu.launch_func {{.*}}%[[D]] : memref<?xi32>
// CHECK-NEXT: call @dhir_gpu_task_done()
// CHECK-NEXT: }
// CHECK-NEXT: call @dhir_gpu_sync_host()
// CHECK-NEXT: mpi.barrier

//--- huge.mlir
#gpu = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 1 : i32, "gpu_arch" = ["sm_75"], "gpu_id" = [0 : i32]>
module attributes {dhir.target_devices = [#gpu]} {
  func.func @huge(%x: memref<2305843009213693952xi32>) {
    %t = "dhir.task"(%x) <{operandSegmentSizes = array<i32: 1, 0, 0, 0>, outRanges = array<i64: 0, 0>, target = #gpu}> ({
      "dhir.yield"() : () -> ()
    }) : (memref<2305843009213693952xi32>) -> !dhir.taskref
    return
  }
}

//--- dynamic.mlir
#gpu = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 1 : i32, "gpu_arch" = ["sm_75"], "gpu_id" = [0 : i32]>
module attributes {dhir.target_devices = [#gpu]} {
  func.func @dynamic(%x: memref<?xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %n = memref.dim %x, %c0 : memref<?xi32>
    %one = arith.constant 1 : i32
    %t = "dhir.task"(%x) <{operandSegmentSizes = array<i32: 0, 1, 0, 0>, outRanges = array<i64: 0, 0>, target = #gpu, partitioned = false}> ({
      scf.parallel (%i) = (%c0) to (%n) step (%c1) {
        memref.store %one, %x[%i] : memref<?xi32>
        scf.reduce
      }
      "dhir.yield"() : () -> ()
    }) : (memref<?xi32>) -> !dhir.taskref
    return
  }
}

//--- gapped.mlir
// A dense pair takes eight bytes. The host's last element cannot be
// represented as a byte displacement from the first.
func.func @gapped(%a: memref<2xi32, strided<[2305843009213693952]>>, %out: memref<2xi32>) {
  linalg.add ins(%a, %a : memref<2xi32, strided<[2305843009213693952]>>, memref<2xi32, strided<[2305843009213693952]>>) outs(%out : memref<2xi32>)
  return
}
