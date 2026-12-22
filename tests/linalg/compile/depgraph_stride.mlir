// REQUIRES: tier0
// DHIR-CATEGORY: depgraph-regression
// A stride-2 subview overlapping a contiguous one must force two levels.
// RUN: %dhir_opt %s %config_4_cpu --std-to-dhir --linalg-to-dhir --dhir-to-mpi | FileCheck %s
// RUN: %dhir_opt %s %config_4_cpu --std-to-dhir --linalg-to-dhir --dhir-to-mpi --debug-depgraph -o /dev/null 2>&1 | FileCheck %s --check-prefix=LEVELS

#map = affine_map<(d0, d1) -> (d0, d1)>

// LEVELS: Dependency (memory): Task 0 {{.*}} -> Task 1 
// LEVELS: Level 0: 1 tasks
// LEVELS: Level 1: 1 tasks

// CHECK-LABEL: func.func @stride_conflict
// CHECK: scf.if
// CHECK: memref.store {{.*}} : memref<1x4xf32>
// CHECK: scf.if
// CHECK: memref.store {{.*}} : memref<1x3xf32, strided<[8, 1], offset: 5>>
// CHECK: mpi.barrier
func.func @stride_conflict(%buf: memref<1x8xf32>, %out1: memref<1x4xf32>, %in2: memref<1x3xf32>) {
  %sv1 = memref.subview %buf[0, 0] [1, 4] [1, 2] : memref<1x8xf32> to memref<1x4xf32, strided<[8, 2]>>
  %sv2 = memref.subview %buf[0, 5] [1, 3] [1, 1] : memref<1x8xf32> to memref<1x3xf32, strided<[8, 1], offset: 5>>

  linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]}
      ins(%sv1 : memref<1x4xf32, strided<[8, 2]>>) outs(%out1 : memref<1x4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %c15 = arith.constant 1.5 : f32
    %v = arith.addf %in, %c15 : f32
    linalg.yield %v : f32
  }
  linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]}
      ins(%in2 : memref<1x3xf32>) outs(%sv2 : memref<1x3xf32, strided<[8, 1], offset: 5>>) {
  ^bb0(%in: f32, %out: f32):
    %c25 = arith.constant 2.5 : f32
    %v = arith.addf %in, %c25 : f32
    linalg.yield %v : f32
  }
  return
}
