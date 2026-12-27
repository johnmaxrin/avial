// REQUIRES: tier0
// DHIR-CATEGORY: gpu-kernels
// RUN: %dhir_opt %s %config_2_gpu --linalg-to-dhir --std-to-dhir -o %t
// RUN: %dhir_opt %t --pass-pipeline='builtin.module(dhir-pipeline{dhir-to-mpi print-ownership})' 2>&1 | FileCheck %s --check-prefixes=TRACE,CHECK
// RUN: %dhir_opt %t --dhir-map-gpu-tasks --emit-bytecode | %dhir_opt --pass-pipeline='builtin.module(dhir-pipeline{dhir-to-mpi})' | FileCheck %s
// RUN: %dhir_opt %s %config_1_gpu --linalg-to-dhir --std-to-dhir --dhir-to-mpi | FileCheck %s

// With idle peers the in-place update reads and writes a single binding.
// A later reader needs the new version. Only the final output reaches host.
// TRACE: device node=0 guard=rank task=0
// TRACE: binding=0 {{.*}} download=0 retain-until-task=1 writeback=private-discharge
// TRACE: device node=0 guard=rank task=1
// TRACE: binding=0 {{.*}} upload=0 download=0 reuse-task=0 slot=0 retain-until-task=2
// TRACE: device node=0 guard=rank task=2
// TRACE: binding=0 {{.*}} download=1
// CHECK-LABEL: func.func @inplace(
// CHECK: gpu.launch_func
// CHECK-NOT: gpu.memcpy
// CHECK: gpu.launch_func
// CHECK-NOT: gpu.memcpy
// CHECK: gpu.launch_func
// CHECK-NEXT: gpu.memcpy
// CHECK-NOT: gpu.memcpy
// CHECK: mpi.barrier
func.func @inplace(%a: memref<64xf32>, %b: memref<64xf32>, %visible: memref<64xf32>) {
  %t = memref.alloc() : memref<64xf32>
  linalg.add ins(%a, %b : memref<64xf32>, memref<64xf32>) outs(%t : memref<64xf32>)
  linalg.mul ins(%t, %b : memref<64xf32>, memref<64xf32>) outs(%t : memref<64xf32>)
  linalg.add ins(%t, %b : memref<64xf32>, memref<64xf32>) outs(%visible : memref<64xf32>)
  memref.dealloc %t : memref<64xf32>
  return
}
