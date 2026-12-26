// REQUIRES: tier0
// DHIR-CATEGORY: linalg-partitioning
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --linalg-to-dhir --distribute-min-work=0 | FileCheck %s

#id = affine_map<(i, j) -> (i, j)>
#transpose = affine_map<(i, j) -> (j, i)>

// The same SSA value occupies two different positions. Each occurrence
// needs its own projection. Only the second output uses its prior contents.
// CHECK-LABEL: func.func @positions(
// CHECK: %[[R:.*]] = memref.subview %arg0[0, 0] [3, 5] [1, 1]
// CHECK: %[[C:.*]] = memref.subview %arg0[0, 0] [5, 3] [1, 1]
// CHECK: "dhir.task"(%[[R]], %[[C]],
// CHECK-SAME: overwrittenOutputs = array<i64: 0>
// CHECK: %[[R1:.*]] = memref.subview %arg0[3, 0] [2, 5] [1, 1]
// CHECK: %[[C1:.*]] = memref.subview %arg0[0, 3] [5, 2] [1, 1]
// CHECK: "dhir.task"(%[[R1]], %[[C1]],
// CHECK-SAME: overwrittenOutputs = array<i64: 0>
func.func @positions(%a: memref<5x5xi32>, %out: memref<5x5xi32>, %acc: memref<5x5xi32>) {
  linalg.generic {indexing_maps = [#id, #transpose, #id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%a, %a : memref<5x5xi32>, memref<5x5xi32>) outs(%out, %acc : memref<5x5xi32>, memref<5x5xi32>) {
  ^bb0(%x: i32, %y: i32, %unused: i32, %old: i32):
    %sum = arith.addi %x, %y : i32
    %next = arith.addi %sum, %old : i32
    linalg.yield %sum, %next : i32, i32
  }
  return
}

// A dynamic width derived from the input cannot establish that every
// column of an independently sized destination is overwritten.
// CHECK-LABEL: func.func @other_width(
// CHECK-NOT: overwrittenOutputs
// CHECK: return
func.func @other_width(%a: memref<5x?xi32>, %out: memref<5x?xi32>) {
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%a : memref<5x?xi32>) outs(%out : memref<5x?xi32>) {
  ^bb0(%x: i32, %unused: i32):
    linalg.yield %x : i32
  }
  return
}
