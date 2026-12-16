// REQUIRES: tier0
// DHIR-CATEGORY: gpu-device-access
// dhir-to-mpi runs dhir-check-device-access after outlining GPU kernels. GPU
// task bodies run as kernels, so the staged device buffers are used only by
// copies, the launch and frees. Without task-parallel-loops, a GPU task's
// loops would run on the host over device memory: an error.

// RUN: %dhir_opt %s %config_1_gpu --linalg-to-dhir --allow-gpu-nodes --std-to-dhir --dhir-to-mpi --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=PIPE
// PIPE: gpu-kernel-outlining
// PIPE-NEXT: dhir-check-device-access

// RUN: %dhir_opt %s %config_1_gpu --linalg-to-dhir --allow-gpu-nodes --std-to-dhir --dhir-to-mpi | FileCheck %s
// CHECK: gpu.launch_func

// RUN: not %dhir_opt %s %config_1_gpu --linalg-to-dhir --allow-gpu-nodes --task-parallel-loops=false --std-to-dhir --dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=HOSTLOOPS
// HOSTLOOPS: error: 'memref.load' uses device memory on the host; only gpu.memcpy may copy between host and device

func.func @add(%a: memref<16x16xf32>, %b: memref<16x16xf32>, %o: memref<16x16xf32>) {
  linalg.add ins(%a, %b : memref<16x16xf32>, memref<16x16xf32>) outs(%o : memref<16x16xf32>)
  return
}
