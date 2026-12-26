// REQUIRES: tier0
// DHIR-CATEGORY: gpu-kernels
// RUN: %dhir_opt %S/joint_selection.mlir %config_1_gpu --affine-to-dhir --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --lower-replicate --dhir-to-mpi | FileCheck %s
// RUN: %dhir_opt %S/joint_selection.mlir %config_3_hetero --affine-to-dhir --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --lower-replicate --dhir-to-mpi | FileCheck %s
// RUN: %dhir_opt %s %config_1_gpu --affine-to-dhir --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --lower-replicate --dhir-to-mpi | FileCheck %s --check-prefix=AFFINE
// CHECK-LABEL: func.func @mapped_then_loop(
// CHECK: gpu.launch_func
// CHECK-NOT: gpu.memcpy
// CHECK: gpu.launch_func
// CHECK: gpu.memcpy
// CHECK: mpi.barrier
// The two task input slots for %tmp point to the same retained allocation.
// CHECK-LABEL: func.func @loop_then_mapped(
// CHECK: gpu.launch_func
// CHECK-NOT: gpu.memcpy
// CHECK: gpu.launch_func
// CHECK: gpu.memcpy
// CHECK: mpi.barrier

// AFFINE-LABEL: func.func @affine_then_mapped(
// AFFINE: gpu.launch_func
// AFFINE-NOT: gpu.memcpy
// AFFINE: gpu.launch_func
// AFFINE: gpu.memcpy
// AFFINE: mpi.barrier
func.func @affine_then_mapped(%a: memref<5xi32> {dhir.replicated}, %out: memref<5xi32> {dhir.replicated}) {
  %tmp = memref.alloc() : memref<5xi32>
  affine.for %i = 0 to 5 {
    %v = affine.load %a[%i] : memref<5xi32>
    %w = arith.addi %v, %v : i32
    affine.store %w, %tmp[%i] : memref<5xi32>
  }
  linalg.mul ins(%tmp, %tmp : memref<5xi32>, memref<5xi32>) outs(%out : memref<5xi32>)
  memref.dealloc %tmp : memref<5xi32>
  return
}
