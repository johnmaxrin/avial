// REQUIRES: tier0
// DHIR-CATEGORY: cost-partition-check
// Verify exact floor-plus-remainder chunks [6, 2, 0, 2] for N=10 over costs [0.25, 0.90, 1.5, 0.55].
// RUN: %dhir_opt %s %config_4_costs --linalg-to-dhir | FileCheck %s

// CHECK-LABEL: func.func @matmul_cost
// CHECK: outRanges = array<i64: 0, 6>
// CHECK-SAME: "node_id" = "node0"
// CHECK: name = "0"
// CHECK: outRanges = array<i64: 6, 8>
// CHECK-SAME: "node_id" = "node1"
// CHECK: name = "1"
// CHECK: outRanges = array<i64: 8, 10>
// CHECK-SAME: "node_id" = "node3"
// CHECK: name = "3"
// CHECK-NOT: "dhir.task"
func.func @matmul_cost(%a: memref<10x3xf32>, %b: memref<3x4xf32>, %c: memref<10x4xf32>) {
  linalg.matmul ins(%a, %b : memref<10x3xf32>, memref<3x4xf32>) outs(%c : memref<10x4xf32>)
  return
}
