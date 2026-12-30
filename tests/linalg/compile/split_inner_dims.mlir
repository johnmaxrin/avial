// REQUIRES: tier0
// DHIR-CATEGORY: linalg-partitioning (the dimension that is split)
// An op is split along the first dimension of its output that is larger than 1. Before, one with a batch of 1 and one
// that reads its input along an inner dimension, as a transpose does, ran on node 0 alone.
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --linalg-to-dhir --distribute-min-work=0 | FileCheck %s

#id = affine_map<(b, i, j) -> (b, i, j)>
#swap = affine_map<(b, i, j) -> (b, j, i)>

// CHECK-LABEL: func.func @batch_of_one(
// CHECK:         memref.subview %{{.*}}[0, 0, 0] [1, 2, 4]
// CHECK-COUNT-4: partitioned = true
// CHECK-NOT:     "dhir.task"
// CHECK:         return
func.func @batch_of_one(%a: memref<1x8x4xf32>, %out: memref<1x8x4xf32>) {
  linalg.add ins(%a, %a : memref<1x8x4xf32>, memref<1x8x4xf32>) outs(%out : memref<1x8x4xf32>)
  return
}

// Each node reads 2 of the input's 8 columns, which no node's rows contain: if a split op wrote the input, every node
// needs all of it.
// CHECK-LABEL: func.func @transpose(
// CHECK-COUNT-3: needBroadcast = false
// CHECK:         memref.subview %{{.*}}[0, 0, 0] [3, 4, 2]
// CHECK-COUNT-4: needBroadcast = false
// CHECK-NOT:     "dhir.task"
// CHECK:         return
func.func @transpose(%a: memref<3x4x8xf32>, %out: memref<8x3x4xf32>) {
  %t = memref.alloc() : memref<3x4x8xf32>
  linalg.add ins(%a, %a : memref<3x4x8xf32>, memref<3x4x8xf32>) outs(%t : memref<3x4x8xf32>)
  linalg.transpose ins(%t : memref<3x4x8xf32>) outs(%out : memref<8x3x4xf32>) permutation = [2, 0, 1]
  memref.dealloc %t : memref<3x4x8xf32>
  return
}

// Two outputs whose first dimensions larger than 1 are different loops: a node's part of one of them would not be
// contiguous.
// CHECK-LABEL: func.func @two_orders(
// CHECK:         partitioned = false
// CHECK-NOT:     "dhir.task"
// CHECK:         return
func.func @two_orders(%a: memref<1x8x4xf32>, %out: memref<1x8x4xf32>, %swapped: memref<1x4x8xf32>) {
  linalg.generic {indexing_maps = [#id, #id, #swap], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%a : memref<1x8x4xf32>) outs(%out, %swapped : memref<1x8x4xf32>, memref<1x4x8xf32>) {
  ^bb0(%x: f32, %o0: f32, %o1: f32):
    linalg.yield %x, %x : f32, f32
  }
  return
}
