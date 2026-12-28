// REQUIRES: tier1, mpi
// DHIR-CATEGORY: GPU kernel reuse
// Two calls with different inputs. Each call has two launches and owns its
// four allocations. The mock checks allocation, transfer and launch counts.
// RUN: env DHIR_GPU_RESIDENCY=none %run_mpi %s --driver %S/gpu_reuse_driver.c --np 1 --config %config_1_gpu --mock-gpu | FileCheck %s --check-prefix=MOCK
// RUN: env DHIR_GPU_RESIDENCY=none DHIR_DISTRIBUTE_MIN_WORK=0 %run_mpi %s --driver %S/gpu_reuse_driver.c --np 3 --config %config_3_hetero --mock-gpu --gpu-ranks 1 | FileCheck %s --check-prefix=MIXED
// MOCK: mock-gpu rank 0: summary allocs=8 frees=8 live=0 live_bytes=0 h2d=4 d2h=2 d2d=0 h2h=0 launches=4
// MIXED: mock-gpu rank 0: summary allocs=8 frees=8 live=0 live_bytes=0 h2d=4 d2h=2 d2d=0 h2h=0 launches=4
// MIXED: mock-gpu rank 1: summary allocs=0 frees=0 live=0 {{.*}} launches=0
// MIXED: mock-gpu rank 2: summary allocs=0 frees=0 live=0 {{.*}} launches=0

func.func @elementwise(%a: memref<5x4xf32>, %b: memref<5x4xf32>, %out: memref<5x4xf32>) {
  %t = memref.alloc() : memref<5x4xf32>
  linalg.add ins(%a, %b : memref<5x4xf32>, memref<5x4xf32>) outs(%t : memref<5x4xf32>)
  linalg.mul ins(%t, %b : memref<5x4xf32>, memref<5x4xf32>) outs(%out : memref<5x4xf32>)
  memref.dealloc %t : memref<5x4xf32>
  return
}
