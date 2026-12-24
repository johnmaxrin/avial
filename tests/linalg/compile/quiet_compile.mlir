// REQUIRES: tier0
// DHIR-CATEGORY: cli
// Compiling linalg ops prints nothing to stderr, whether they are split over the nodes or run on one, and on CPU and
// GPU nodes. --debug-depgraph turns the compiler's logs on.
// RUN: %dhir_opt %s %config_4_cpu --mpi-impl=openmpi --linalg-to-dhir --std-to-dhir --dhir-to-mpi --lower-to-llvm -o /dev/null 2>&1 | count 0
// RUN: %dhir_opt %s %config_4_cpu --mpi-impl=openmpi --linalg-to-dhir --distribute-min-work=0 --task-parallel-min-work=0 --std-to-dhir --dhir-to-mpi --lower-to-llvm -o /dev/null 2>&1 | count 0
// RUN: %dhir_opt %s %config_3_hetero --mpi-impl=openmpi --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi --lower-to-llvm -o /dev/null 2>&1 | count 0
// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi --debug-depgraph -o /dev/null 2>&1 | FileCheck %s --check-prefix=LOGS

// LOGS: -- Building task dependency graph

func.func @matmul_twice(%a: memref<8x8xf32>, %b: memref<8x8xf32>, %out: memref<8x8xf32>) {
  %zero = arith.constant 0.0 : f32
  %tmp = memref.alloc() : memref<8x8xf32>
  linalg.fill ins(%zero : f32) outs(%tmp : memref<8x8xf32>)
  linalg.matmul ins(%a, %b : memref<8x8xf32>, memref<8x8xf32>) outs(%tmp : memref<8x8xf32>)
  linalg.fill ins(%zero : f32) outs(%out : memref<8x8xf32>)
  linalg.matmul ins(%tmp, %b : memref<8x8xf32>, memref<8x8xf32>) outs(%out : memref<8x8xf32>)
  memref.dealloc %tmp : memref<8x8xf32>
  return
}
