// REQUIRES: tier0
// DHIR-CATEGORY: gpu-kernels
// RUN: %dhir_opt %s --pass-pipeline='builtin.module(dhir-pipeline{std-to-dhir})' -o %t.tasks
// RUN: not %dhir_opt %t.tasks --pass-pipeline='builtin.module(dhir-pipeline{dhir-to-mpi})' 2>&1 | FileCheck %s
// RUN: %dhir_opt %t.tasks --dhir-map-gpu-tasks --emit-bytecode -o %t.mapped
// RUN: not %dhir_opt %t.mapped --pass-pipeline='builtin.module(dhir-pipeline{dhir-to-mpi})' 2>&1 | FileCheck %s
// CHECK: error: 'memref.load' op GPU staging separates overlapping views of a write and later read

// The second launch must see seven at tmp[i+1] after writing window[i].
// Reusing tmp while allocating window separately would yield one instead.
#gpu = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 1 : i32, "gpu_arch" = ["sm_75"], "gpu_id" = [0 : i32]>
module attributes {dhir.target_devices = [#gpu]} {
  func.func @stage(%out: memref<5xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c5 = arith.constant 5 : index
    %c6 = arith.constant 6 : index
    %one = arith.constant 1 : i32
    %seven = arith.constant 7 : i32
    %tmp = memref.alloc() : memref<6xi32>
    %window = memref.subview %tmp[1] [5] [1] : memref<6xi32> to memref<5xi32, strided<[1], offset: 1>>
    %a = "dhir.task"(%tmp) <{operandSegmentSizes = array<i32: 0, 1, 0, 0>, outRanges = array<i64: 0, 6>, target = #gpu, partitioned = false, localOutputs = array<i64: 0>}> ({
      scf.parallel (%i) = (%c0) to (%c6) step (%c1) {
        memref.store %one, %tmp[%i] : memref<6xi32>
        scf.reduce
      }
      "dhir.yield"() : () -> ()
    }) : (memref<6xi32>) -> !dhir.taskref
    %b = "dhir.task"(%tmp, %window, %out) <{operandSegmentSizes = array<i32: 1, 2, 0, 0>, outRanges = array<i64: 0, 5>, target = #gpu, partitioned = false}> ({
      scf.parallel (%i) = (%c0) to (%c5) step (%c1) {
        %j = arith.addi %i, %c1 : index
        memref.store %seven, %window[%i] : memref<5xi32, strided<[1], offset: 1>>
        %x = memref.load %tmp[%j] : memref<6xi32>
        memref.store %x, %out[%i] : memref<5xi32>
        scf.reduce
      }
      "dhir.yield"() : () -> ()
    }) : (memref<6xi32>, memref<5xi32, strided<[1], offset: 1>>, memref<5xi32>) -> !dhir.taskref
    memref.dealloc %tmp : memref<6xi32>
    return
  }
}
