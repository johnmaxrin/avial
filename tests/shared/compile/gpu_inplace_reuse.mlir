// REQUIRES: tier0
// DHIR-CATEGORY: gpu-kernels
// RUN: %dhir_opt %s %config_2_gpu --linalg-to-dhir --std-to-dhir -o %t
// RUN: %dhir_opt %t --pass-pipeline='builtin.module(dhir-pipeline{dhir-to-mpi print-ownership})' 2>&1 | FileCheck %s --check-prefixes=TRACE,CHECK,TWO
// RUN: %dhir_opt %t --dhir-map-gpu-tasks --emit-bytecode | %dhir_opt --pass-pipeline='builtin.module(dhir-pipeline{dhir-to-mpi})' | FileCheck %s --check-prefixes=CHECK,TWO
// RUN: %dhir_opt %s %config_1_gpu --linalg-to-dhir --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefixes=CHECK,ONE

// With idle peers the in-place update reads and writes a single binding.
// A later reader needs the new version. Only the final output reaches host.
// TRACE: device node=0 guard=rank task=0
// TRACE: binding=0 {{.*}} download=0 retain-until-task=1 writeback=private-discharge
// TRACE: device node=0 guard=rank task=1
// TRACE: binding=0 {{.*}} upload=0 download=0 reuse-task=0 slot=0 retain-until-task=2
// TRACE: device node=0 guard=rank task=2
// TRACE: binding=0 {{.*}} download=1
// CHECK-LABEL: func.func @inplace(
// CHECK: call @dhir_gpu_task_uses({{.*}}, %c6_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_task_link(%c-1_i32{{[_0-9]*}}, %c1_i32{{[_0-9]*}}, %c1_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_task_link(%c-1_i32{{[_0-9]*}}, %c1_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}})
// CHECK: gpu.launch_func
// CHECK-NEXT: call @dhir_gpu_task_done()
// CHECK-NOT: @dhir_gpu_{{host_access|sync_host|before_exchange}}
// TWO: call @dhir_gpu_task_uses({{.*}}, %c3_i32{{[_0-9]*}})
// TWO: call @dhir_gpu_task_link(%c0_i32{{[_0-9]*}}, %c1_i32{{[_0-9]*}}, %c1_i32{{[_0-9]*}})
// One GPU uses separate read and write views of %t. Its input comes from
// the first launch, and the fresh output feeds the third launch.
// ONE: call @dhir_gpu_task_uses({{.*}}, %c6_i32{{[_0-9]*}})
// ONE: call @dhir_gpu_task_link(%c-1_i32{{[_0-9]*}}, %c1_i32{{[_0-9]*}}, %c1_i32{{[_0-9]*}})
// ONE: call @dhir_gpu_task_uses({{.*}}, %c1_i32{{[_0-9]*}})
// ONE: call @dhir_gpu_task_link(%c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_task_uses({{.*}}, %c1_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_task_link(%c2_i32{{[_0-9]*}}, %c1_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}})
// CHECK-NOT: call @dhir_gpu_task_uses(
// CHECK: gpu.launch_func
// CHECK-NEXT: call @dhir_gpu_task_done()
// CHECK-NOT: @dhir_gpu_{{host_access|sync_host|before_exchange}}
// CHECK: call @dhir_gpu_task_uses({{.*}}, %c6_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_task_uses({{.*}}, %c1_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_task_link(%c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_task_uses({{.*}}, %c1_i32{{[_0-9]*}})
// TWO: call @dhir_gpu_task_link(%c1_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}})
// ONE: call @dhir_gpu_task_link(%c2_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}})
// CHECK: gpu.launch_func
// CHECK-NEXT: call @dhir_gpu_task_done()
// CHECK: call @dhir_gpu_discard(
// CHECK-NEXT: memref.dealloc
// CHECK: call @dhir_gpu_sync_host()
// CHECK-NEXT: mpi.barrier
func.func @inplace(%a: memref<64xf32>, %b: memref<64xf32>, %visible: memref<64xf32>) {
  %t = memref.alloc() : memref<64xf32>
  linalg.add ins(%a, %b : memref<64xf32>, memref<64xf32>) outs(%t : memref<64xf32>)
  linalg.mul ins(%t, %b : memref<64xf32>, memref<64xf32>) outs(%t : memref<64xf32>)
  linalg.add ins(%t, %b : memref<64xf32>, memref<64xf32>) outs(%visible : memref<64xf32>)
  memref.dealloc %t : memref<64xf32>
  return
}
