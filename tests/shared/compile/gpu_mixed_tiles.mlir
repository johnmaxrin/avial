// REQUIRES: tier0
// DHIR-CATEGORY: gpu-kernels
// RUN: %dhir_opt %S/joint_selection.mlir %config_1_gpu --affine-to-dhir --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --lower-replicate --dhir-to-mpi | FileCheck %s
// RUN: %dhir_opt %S/joint_selection.mlir %config_3_hetero --affine-to-dhir --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --lower-replicate --dhir-to-mpi | FileCheck %s
// RUN: %dhir_opt %s %config_1_gpu --affine-to-dhir --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --lower-replicate --dhir-to-mpi | FileCheck %s --check-prefix=AFFINE
// CHECK-LABEL: func.func @mapped_then_loop(
// CHECK: call @dhir_gpu_task_uses({{.*}}, %c6_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_task_link(%c-1_i32{{[_0-9]*}}, %c1_i32{{[_0-9]*}}, %c1_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_task_uses({{.*}}, %c1_i32{{[_0-9]*}})
// CHECK: gpu.launch_func
// CHECK-NEXT: call @dhir_gpu_task_done()
// CHECK-NOT: @dhir_gpu_{{host_access|sync_host|before_exchange}}
// CHECK: call @dhir_gpu_task_uses({{.*}}, %c6_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_task_uses({{.*}}, %c1_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_task_link(%c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_acquire(%c0_i32
// CHECK: call @dhir_gpu_acquire(%c1_i32
// CHECK-NOT: call @dhir_gpu_acquire(
// CHECK: gpu.launch_func
// CHECK-NEXT: call @dhir_gpu_task_done()
// CHECK: call @dhir_gpu_discard(
// CHECK-NEXT: memref.dealloc
// CHECK: call @dhir_gpu_sync_host()
// CHECK-NEXT: mpi.barrier
// The two task input slots for %tmp point to the same retained allocation.
// CHECK-LABEL: func.func @loop_then_mapped(
// CHECK: call @dhir_gpu_task_uses({{.*}}, %c6_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_task_link(%c-1_i32{{[_0-9]*}}, %c1_i32{{[_0-9]*}}, %c1_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_task_uses({{.*}}, %c1_i32{{[_0-9]*}})
// CHECK: gpu.launch_func
// CHECK-NEXT: call @dhir_gpu_task_done()
// CHECK-NOT: @dhir_gpu_{{host_access|sync_host|before_exchange}}
// CHECK: call @dhir_gpu_task_uses({{.*}}, %c6_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_task_uses({{.*}}, %c1_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_task_link(%c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_acquire(%c0_i32
// CHECK: call @dhir_gpu_acquire(%c1_i32
// CHECK-NOT: call @dhir_gpu_acquire(
// CHECK: gpu.launch_func
// CHECK-NEXT: call @dhir_gpu_task_done()
// CHECK: call @dhir_gpu_discard(
// CHECK-NEXT: memref.dealloc
// CHECK: call @dhir_gpu_sync_host()
// CHECK-NEXT: mpi.barrier

// AFFINE-LABEL: func.func @affine_then_mapped(
// AFFINE: call @dhir_gpu_task_uses({{.*}}, %c6_i32{{[_0-9]*}})
// AFFINE: call @dhir_gpu_task_link(%c-1_i32{{[_0-9]*}}, %c1_i32{{[_0-9]*}}, %c1_i32{{[_0-9]*}})
// AFFINE: call @dhir_gpu_task_uses({{.*}}, %c1_i32{{[_0-9]*}})
// AFFINE: gpu.launch_func
// AFFINE-NEXT: call @dhir_gpu_task_done()
// AFFINE-NOT: @dhir_gpu_{{host_access|sync_host|before_exchange}}
// AFFINE: call @dhir_gpu_task_uses({{.*}}, %c6_i32{{[_0-9]*}})
// AFFINE: call @dhir_gpu_task_uses({{.*}}, %c1_i32{{[_0-9]*}})
// AFFINE: call @dhir_gpu_task_link(%c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}})
// AFFINE: call @dhir_gpu_acquire(%c0_i32
// AFFINE: call @dhir_gpu_acquire(%c1_i32
// AFFINE-NOT: call @dhir_gpu_acquire(
// AFFINE: gpu.launch_func
// AFFINE-NEXT: call @dhir_gpu_task_done()
// AFFINE: call @dhir_gpu_discard(
// AFFINE-NEXT: memref.dealloc
// AFFINE: call @dhir_gpu_sync_host()
// AFFINE-NEXT: mpi.barrier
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
