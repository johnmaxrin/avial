// REQUIRES: tier0
// DHIR-CATEGORY: linalg-partitioning (layouts whose rows cannot be split or sent)
// An op runs on node 0 if one of its operands has no strides, as there is no subview of it, or if its rows would have to be
// sent but have gaps. Before, ops with a batch of 1 were split all the same, and dhir-to-mpi or the split itself failed.
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --linalg-to-dhir --verify-diagnostics | FileCheck %s
// RUN: %dhir_opt %s --dhir-attach-topology=config=%configs/system_config_4_cpu.json --convert-linalg-to-dhir --verify-diagnostics -o /dev/null
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --linalg-to-dhir --distribute-min-work=0 --verify-diagnostics | FileCheck %s
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --linalg-to-dhir --std-to-dhir --dhir-to-mpi --verify-diagnostics -o /dev/null
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi --verify-diagnostics -o /dev/null

// CHECK-LABEL: func.func @output_with_gaps(
// CHECK:         partitioned = false
// CHECK-NOT:     "dhir.task"
// CHECK:         return
func.func @output_with_gaps(%a: memref<1x128x128xf32>, %b: memref<1x128x128xf32>, %out: memref<1x128x128xf32, strided<[32768, 256, 1]>>) {
  // expected-warning @below {{fallback to logical node 0 for 'linalg.batch_matmul' in @output_with_gaps (the split requires an unsupported buffer transfer)}}
  linalg.batch_matmul ins(%a, %b : memref<1x128x128xf32>, memref<1x128x128xf32>) outs(%out : memref<1x128x128xf32, strided<[32768, 256, 1]>>)
  return
}

// The same without the batch.
// CHECK-LABEL: func.func @output_with_gaps_2d(
// CHECK:         partitioned = false
// CHECK-NOT:     "dhir.task"
// CHECK:         return
func.func @output_with_gaps_2d(%a: memref<128x128xf32>, %b: memref<128x128xf32>, %out: memref<128x128xf32, strided<[256, 1]>>) {
  // expected-warning @below {{fallback to logical node 0 for 'linalg.matmul' in @output_with_gaps_2d (the split requires an unsupported buffer transfer)}}
  linalg.matmul ins(%a, %b : memref<128x128xf32>, memref<128x128xf32>) outs(%out : memref<128x128xf32, strided<[256, 1]>>)
  return
}

// CHECK-LABEL: func.func @input_without_strides(
// CHECK:         partitioned = false
// CHECK-NOT:     "dhir.task"
// CHECK:         return
func.func @input_without_strides(%a: memref<128x128xf32, affine_map<(i, j) -> (i * 256 + j mod 128)>>, %b: memref<128x128xf32>, %out: memref<128x128xf32>) {
  // expected-warning @below {{fallback to logical node 0 for 'linalg.matmul' in @input_without_strides (cannot slice the layout of operand 0)}}
  linalg.matmul ins(%a, %b : memref<128x128xf32, affine_map<(i, j) -> (i * 256 + j mod 128)>>, memref<128x128xf32>) outs(%out : memref<128x128xf32>)
  return
}

// Rows with gaps that stay on the node that wrote them are no reason not to split.
// CHECK-LABEL: func.func @gaps_not_sent(
// CHECK-COUNT-4: localOutputs = array<i64: 0>
// CHECK-COUNT-4: partitioned = true
// CHECK:         return
func.func @gaps_not_sent(%a: memref<128x128xf32>, %b: memref<128x128xf32>, %out: memref<128x128xf32>) {
  %t = memref.alloc() : memref<128x256xf32>
  %zero = arith.constant 0.0 : f32
  linalg.fill ins(%zero : f32) outs(%t : memref<128x256xf32>)
  %v = memref.subview %t[0, 0] [128, 128] [1, 1] : memref<128x256xf32> to memref<128x128xf32, strided<[256, 1]>>
  linalg.matmul ins(%a, %b : memref<128x128xf32>, memref<128x128xf32>) outs(%v : memref<128x128xf32, strided<[256, 1]>>)
  linalg.matmul ins(%v, %b : memref<128x128xf32, strided<[256, 1]>>, memref<128x128xf32>) outs(%out : memref<128x128xf32>)
  memref.dealloc %t : memref<128x256xf32>
  return
}
