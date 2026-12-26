// REQUIRES: tier0
// DHIR-CATEGORY: linalg-partitioning (which ops are worth messages)
// An op is split over the nodes only if that saves more work than its messages cost. Before, every op that could be
// split was.
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --linalg-to-dhir | FileCheck %s --check-prefixes=CHECK,DEFAULT
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --linalg-to-dhir --distribute-min-work=0 -o %t.zero.mlir
// RUN: FileCheck %s --check-prefixes=CHECK,ZERO --input-file=%t.zero.mlir
// The threshold can be given to the pass and in both interfaces of the pipeline.
// RUN: %dhir_opt %s --pass-pipeline="builtin.module(dhir-attach-topology{config=%configs/system_config_4_cpu.json},dhir-pipeline{linalg-to-dhir distribute-min-work=0})" -o %t.option.mlir
// RUN: diff %t.zero.mlir %t.option.mlir
// RUN: %dhir_opt %s --dhir-attach-topology=config=%configs/system_config_4_cpu.json --convert-linalg-to-dhir=min-work=0 | FileCheck %s --check-prefixes=CHECK,ZERO

// 32 units of work.
// CHECK-LABEL:   func.func @small(
// DEFAULT:         partitioned = false
// DEFAULT-NOT:     "dhir.task"
// ZERO-COUNT-4:    partitioned = true
// CHECK:           return
func.func @small(%a: memref<4x4xf32>, %out: memref<4x4xf32>) {
  linalg.add ins(%a, %a : memref<4x4xf32>, memref<4x4xf32>) outs(%out : memref<4x4xf32>)
  return
}

// 3 x 2^21 units, and 48 KiB for node 0 to receive.
// CHECK-LABEL:   func.func @large(
// CHECK-COUNT-4:   partitioned = true
// CHECK:           return
func.func @large(%a: memref<128x128xf32>, %b: memref<128x128xf32>, %out: memref<128x128xf32>) {
  linalg.matmul ins(%a, %b : memref<128x128xf32>, memref<128x128xf32>) outs(%out : memref<128x128xf32>)
  return
}

// 65536 units, of which splitting saves 3/4 (49152): more than a message without contents costs (32768), but less than one
// with the 96 KiB that node 0 receives (131072).
// CHECK-LABEL:   func.func @mostly_messages(
// DEFAULT:         partitioned = false
// DEFAULT-NOT:     "dhir.task"
// ZERO-COUNT-4:    partitioned = true
// CHECK:           return
func.func @mostly_messages(%a: memref<128x256xf32>, %out: memref<128x256xf32>) {
  linalg.add ins(%a, %a : memref<128x256xf32>, memref<128x256xf32>) outs(%out : memref<128x256xf32>)
  return
}

// The same, but the next op reads each node's rows there: its output needs no messages, and it is split.
// CHECK-LABEL:   func.func @before_large(
// CHECK-COUNT-8:   partitioned = true
// CHECK:           return
func.func @before_large(%a: memref<128x256xf32>, %b: memref<256x64xf32>, %out: memref<128x64xf32>) {
  %t = memref.alloc() : memref<128x256xf32>
  linalg.add ins(%a, %a : memref<128x256xf32>, memref<128x256xf32>) outs(%t : memref<128x256xf32>)
  linalg.matmul ins(%t, %b : memref<128x256xf32>, memref<256x64xf32>) outs(%out : memref<128x64xf32>)
  memref.dealloc %t : memref<128x256xf32>
  return
}

// Together, the two ops save less work than the gather of the result costs. Either of them alone on node 0 would still
// need that message, so they move there together.
// CHECK-LABEL:   func.func @small_chain(
// DEFAULT-COUNT-2: partitioned = false
// DEFAULT-NOT:     "dhir.task"
// ZERO-COUNT-8:    partitioned = true
// CHECK:           return
func.func @small_chain(%a: memref<8x4xf32>, %out: memref<8x4xf32>) {
  %t = memref.alloc() : memref<8x4xf32>
  linalg.add ins(%a, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%t : memref<8x4xf32>)
  linalg.add ins(%t, %t : memref<8x4xf32>, memref<8x4xf32>) outs(%out : memref<8x4xf32>)
  memref.dealloc %t : memref<8x4xf32>
  return
}

// The chain ends in an op that is worth splitting, so all of it stays split.
// CHECK-LABEL:   func.func @chain_before_large(
// CHECK-COUNT-12:  partitioned = true
// CHECK:           return
func.func @chain_before_large(%a: memref<128x8xf32>, %b: memref<8x1024xf32>, %out: memref<128x1024xf32>) {
  %t = memref.alloc() : memref<128x8xf32>
  %u = memref.alloc() : memref<128x8xf32>
  linalg.add ins(%a, %a : memref<128x8xf32>, memref<128x8xf32>) outs(%t : memref<128x8xf32>)
  linalg.mul ins(%t, %a : memref<128x8xf32>, memref<128x8xf32>) outs(%u : memref<128x8xf32>)
  linalg.matmul ins(%u, %b : memref<128x8xf32>, memref<8x1024xf32>) outs(%out : memref<128x1024xf32>)
  memref.dealloc %t : memref<128x8xf32>
  memref.dealloc %u : memref<128x8xf32>
  return
}

// Every node computes the 8 values itself, as they come from constants, rather than receive them.
// CHECK-LABEL:   func.func @everywhere(
// DEFAULT-NOT:     needBroadcast = true
// ZERO-COUNT-4:    needBroadcast = false
// CHECK:           return
func.func @everywhere(%x: memref<64x8xf32>, %y: memref<64x8xf32>) {
  %one = arith.constant 1.0 : f32
  %t = memref.alloc() : memref<8xf32>
  linalg.fill ins(%one : f32) outs(%t : memref<8xf32>)
  linalg.add ins(%t, %t : memref<8xf32>, memref<8xf32>) outs(%t : memref<8xf32>)
  %u = memref.alloc() : memref<64x8xf32>
  linalg.broadcast ins(%t : memref<8xf32>) outs(%u : memref<64x8xf32>) dimensions = [0]
  linalg.mul ins(%x, %u : memref<64x8xf32>, memref<64x8xf32>) outs(%y : memref<64x8xf32>)
  memref.dealloc %t : memref<8xf32>
  memref.dealloc %u : memref<64x8xf32>
  return
}

// A partial update on node 0 invalidates the replicated fill. The add needs
// that update, and its result must reach the subsequent load on every node.
// CHECK-LABEL:   func.func @after_task(
// CHECK:           name = "given"
// CHECK:           name = "unpartitioned", needBroadcast = false
// CHECK-SAME:      partitioned = false
// CHECK-SAME:      "node_id" = "node0"
// CHECK-NOT:       "dhir.task"
// CHECK:           return
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @after_task(%a: memref<8xf32>, %first: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  %t = memref.alloc() : memref<8xf32>
  %zero = arith.constant 0.0 : f32
  linalg.fill ins(%zero : f32) outs(%t : memref<8xf32>)
  %ref = "dhir.task"(%a, %t) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, outRanges = array<i64: 0, 8>, target = #node0, partitioned = false, name = "given"}> ({
    %x = memref.load %a[%c0] : memref<8xf32>
    memref.store %x, %t[%c0] : memref<8xf32>
    "dhir.yield"() : () -> ()
  }) : (memref<8xf32>, memref<8xf32>) -> !dhir.taskref
  linalg.add ins(%t, %t : memref<8xf32>, memref<8xf32>) outs(%t : memref<8xf32>)
  %y = memref.load %t[%c0] : memref<8xf32>
  memref.store %y, %first[%c0] : memref<1xf32>
  memref.dealloc %t : memref<8xf32>
  return
}
