// REQUIRES: tier0
// DHIR-CATEGORY: linalg-partitioning (outputs that are written again; nodes without rows)
// Once a later op writes the same memref, passing on its rows is up to that op.
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --linalg-to-dhir --distribute-min-work=0 | FileCheck %s

// CHECK-LABEL: func.func @overwritten(
// CHECK-COUNT-4: localOutputs = array<i64: 0>
// CHECK-NOT:     localOutputs
// CHECK:         return
func.func @overwritten(%a: memref<8x4xf32>, %out: memref<8x4xf32>) {
  linalg.add ins(%a, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%out : memref<8x4xf32>)
  linalg.mul ins(%a, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%out : memref<8x4xf32>)
  return
}

// The matmul between the two reads all rows of the first one's.
// CHECK-LABEL: func.func @read_before_overwritten(
// CHECK-COUNT-4: needBroadcast = true
// CHECK-NOT:     needBroadcast = true
// CHECK:         return
func.func @read_before_overwritten(%a: memref<8x4xf32>, %m: memref<8x8xf32>, %o2: memref<8x4xf32>, %out: memref<8x4xf32>) {
  linalg.add ins(%a, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%out : memref<8x4xf32>)
  linalg.matmul ins(%m, %out : memref<8x8xf32>, memref<8x4xf32>) outs(%o2 : memref<8x4xf32>)
  linalg.mul ins(%a, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%out : memref<8x4xf32>)
  return
}

// The second op writes only 2 of the rows: the caller gets the others from the first.
// CHECK-LABEL: func.func @partly_overwritten(
// CHECK-COUNT-4: needBroadcast = false
// CHECK-NOT:     localOutputs
// CHECK:         return
func.func @partly_overwritten(%a: memref<8x4xf32>, %b: memref<2x4xf32>, %out: memref<8x4xf32>) {
  linalg.add ins(%a, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%out : memref<8x4xf32>)
  %v = memref.subview %out[0, 0] [2, 4] [1, 1] : memref<8x4xf32> to memref<2x4xf32, strided<[4, 1]>>
  linalg.add ins(%b, %b : memref<2x4xf32>, memref<2x4xf32>) outs(%v : memref<2x4xf32, strided<[4, 1]>>)
  return
}

// Every node runs the fill.
// CHECK-LABEL: func.func @filled(
// CHECK-COUNT-4: localOutputs = array<i64: 0>
// CHECK:         memref.store %cst, %arg1
// CHECK:         return
func.func @filled(%a: memref<8x4xf32>, %out: memref<8x4xf32>) {
  %zero = arith.constant 0.0 : f32
  linalg.add ins(%a, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%out : memref<8x4xf32>)
  linalg.fill ins(%zero : f32) outs(%out : memref<8x4xf32>)
  return
}

// 3 rows on 4 nodes: the fourth has none, of either op.
// CHECK-LABEL: func.func @idle_node(
// CHECK-COUNT-3: localOutputs = array<i64: 0>
// CHECK:         return
func.func @idle_node(%a: memref<3x4xf32>, %out: memref<3x4xf32>) {
  %t = memref.alloc() : memref<3x4xf32>
  linalg.add ins(%a, %a : memref<3x4xf32>, memref<3x4xf32>) outs(%t : memref<3x4xf32>)
  linalg.add ins(%t, %t : memref<3x4xf32>, memref<3x4xf32>) outs(%out : memref<3x4xf32>)
  return
}

// The first node wrote rows 0 and 1 of 8, but the second one reads row 1 of the first 3.
// CHECK-LABEL: func.func @idle_reader(
// CHECK-COUNT-4: needBroadcast = true
// CHECK-NOT:     needBroadcast = true
// CHECK:         return
func.func @idle_reader(%a: memref<8x4xf32>, %out: memref<3x4xf32>) {
  %t = memref.alloc() : memref<8x4xf32>
  linalg.add ins(%a, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%t : memref<8x4xf32>)
  %v = memref.subview %t[0, 0] [3, 4] [1, 1] : memref<8x4xf32> to memref<3x4xf32, strided<[4, 1]>>
  linalg.add ins(%v, %v : memref<3x4xf32, strided<[4, 1]>>, memref<3x4xf32, strided<[4, 1]>>) outs(%out : memref<3x4xf32>)
  return
}
