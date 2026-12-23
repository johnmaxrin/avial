// REQUIRES: tier0
// DHIR-CATEGORY: cost-partition-check
// N=10 over costs [0.25, 0.90, 1.5, 0.55] must split into [5, 2, 1, 2]: the
// shares are [5.27, 1.46, 0.88, 2.39] rows, and the two rows left after the
// whole parts go to the largest fractions (node2's 0.88, node1's 0.46).
// RUN: %dhir_opt %s %config_4_costs --linalg-to-dhir --distribute-min-work=0 | FileCheck %s

// CHECK-LABEL: func.func @matmul_cost
// CHECK: name = "0"
// CHECK-SAME: outRanges = array<i64: 0, 5>
// CHECK-SAME: "node_id" = "node0"
// CHECK: name = "1"
// CHECK-SAME: outRanges = array<i64: 5, 7>
// CHECK-SAME: "node_id" = "node1"
// CHECK: name = "2"
// CHECK-SAME: outRanges = array<i64: 7, 8>
// CHECK-SAME: "node_id" = "node2"
// CHECK: name = "3"
// CHECK-SAME: outRanges = array<i64: 8, 10>
// CHECK-SAME: "node_id" = "node3"
// CHECK-NOT: "dhir.task"
func.func @matmul_cost(%a: memref<10x3xf32>, %b: memref<3x4xf32>, %c: memref<10x4xf32>) {
  linalg.matmul ins(%a, %b : memref<10x3xf32>, memref<3x4xf32>) outs(%c : memref<10x4xf32>)
  return
}
