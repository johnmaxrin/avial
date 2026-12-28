// REQUIRES: tier0
// DHIR-CATEGORY: gpu-kernels
// A malformed grid in the second task must leave the first one untouched.
// RUN: not %dhir_opt %s --dhir-map-gpu-tasks --mlir-print-ir-after-failure -o /dev/null 2>&1 | FileCheck %s --implicit-check-not='@dhir_gpu_' --implicit-check-not='dhir.device_memory'
// RUN: not %dhir_opt %s --convert-std-to-dhir --convert-dhir-to-mpi --mlir-print-ir-after-failure -o /dev/null 2>&1 | FileCheck %s --implicit-check-not='@dhir_gpu_' --implicit-check-not='dhir.device_memory'
// RUN: sed 's/map = (d0) -> (d0),/map = (d0) -> (d0 + 1),/' %s | not %dhir_opt --dhir-map-gpu-tasks -o /dev/null 2>&1 | FileCheck %s --check-prefix=INDEX
// CHECK: error: mapped GPU block exceeds CUDA thread limit
// CHECK: IR Dump After
// CHECK-NOT: gpu.alloc
// CHECK: "dhir.task"
// CHECK: scf.parallel
// CHECK-NEXT: memref.store
// CHECK-NOT: mapping =
// CHECK: "dhir.task"
// CHECK: mapping = [#gpu.loop_dim_map<processor = thread_x
// CHECK-NOT: gpu.alloc
// INDEX: error: expected identity GPU index and bound mappings

#gpu = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 1 : i32, "gpu_arch" = ["sm_75"], "gpu_id" = [0 : i32]>
module attributes {dhir.target_devices = [#gpu]} {
  func.func @both(%a: memref<8xi32>, %b: memref<2048xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c2048 = arith.constant 2048 : index
    %one = arith.constant 1 : i32
    %t0 = "dhir.task"(%a) <{operandSegmentSizes = array<i32: 0, 1, 0, 0>, outRanges = array<i64: 0, 8>, target = #gpu, partitioned = false}> ({
      scf.parallel (%i) = (%c0) to (%c8) step (%c1) {
        memref.store %one, %a[%i] : memref<8xi32>
        scf.reduce
      }
      "dhir.yield"() : () -> ()
    }) : (memref<8xi32>) -> !dhir.taskref
    %t1 = "dhir.task"(%b) <{operandSegmentSizes = array<i32: 0, 1, 0, 0>, outRanges = array<i64: 0, 2048>, target = #gpu, partitioned = false}> ({
      scf.parallel (%i) = (%c0) to (%c2048) step (%c1) {
        memref.store %one, %b[%i] : memref<2048xi32>
        scf.reduce
      } {mapping = [#gpu.loop_dim_map<processor = thread_x, map = (d0) -> (d0), bound = (d0) -> (d0)>]}
      "dhir.yield"() : () -> ()
    }) : (memref<2048xi32>) -> !dhir.taskref
    return
  }
}
