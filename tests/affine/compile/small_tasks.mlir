// REQUIRES: tier0
// DHIR-CATEGORY: parallel-outer
// A task made from an affine loop runs on several OpenMP threads only if its part of the loop has enough work, as one
// made from a linalg op does. Before, every such task did, however small.
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi | FileCheck %s
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi | FileCheck %s --check-prefix=ZERO
// task-parallel-loops=false holds for these tasks too. Before, it did not.
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-loops=false --lower-converge --dhir-to-mpi | FileCheck %s --check-prefix=OFF --implicit-check-not=omp.
// A task on a GPU node is a kernel whatever its size.
// RUN: %dhir_opt %s %config_2_gpu --affine-to-dhir --std-to-dhir --lower-replicate | FileCheck %s --check-prefix=GPU

// 4 rows of 8 on each node, an addition and a store each: 64 units of work.
// CHECK-LABEL: func.func @small(
// CHECK-NOT:     omp.
// CHECK:         arith.addf
// CHECK-NOT:     omp.
// CHECK:         return
// OFF-LABEL:   func.func @small(
// GPU:         "small"
// GPU-COUNT-2: scf.parallel
// ZERO-LABEL:  func.func @small(
// ZERO-COUNT-4:  omp.parallel
func.func @small(%a: memref<16x8xf32>, %b: memref<16x8xf32>) {
  affine.for %i = 0 to 16 {
    affine.for %j = 0 to 8 {
      %x = affine.load %a[%i, %j] : memref<16x8xf32>
      %y = arith.addf %x, %x : f32
      affine.store %y, %b[%i, %j] : memref<16x8xf32>
    }
  }
  return
}

// 131072 units on each node.
// CHECK-LABEL: func.func @large(
// CHECK-COUNT-4: omp.parallel
// CHECK:         return
func.func @large(%a: memref<512x512xf32>, %b: memref<512x512xf32>) {
  affine.for %i = 0 to 512 {
    affine.for %j = 0 to 512 {
      %x = affine.load %a[%i, %j] : memref<512x512xf32>
      %y = arith.addf %x, %x : f32
      affine.store %y, %b[%i, %j] : memref<512x512xf32>
    }
  }
  return
}

// The inner loop's trip count is not known at compile time: it may be large.
// CHECK-LABEL: func.func @unknown(
// CHECK:         omp.parallel
// CHECK:         return
func.func @unknown(%a: memref<16x?xf32>, %b: memref<16x?xf32>, %n: index) {
  affine.for %i = 0 to 16 {
    affine.for %j = 0 to %n {
      %x = affine.load %a[%i, %j] : memref<16x?xf32>
      %y = arith.addf %x, %x : f32
      affine.store %y, %b[%i, %j] : memref<16x?xf32>
    }
  }
  return
}
