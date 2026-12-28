// REQUIRES: tier0
// DHIR-CATEGORY: linalg-partitioning (which ops are worth messages)
// A GPU does far more work than a CPU node in the time of a message, so an op has to be larger to be split over GPUs.
// Two GPUs of one node count as two nodes do.
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --linalg-to-dhir | FileCheck %s --check-prefixes=CHECK,CPUS,CPUS0
// RUN: %dhir_opt %s %configs/system_config_2_gpu.json --linalg-to-dhir | FileCheck %s --check-prefixes=CHECK,GPUS
// RUN: %dhir_opt %s %configs/system_config_1_node_2_gpus.json --linalg-to-dhir | FileCheck %s --check-prefixes=CHECK,GPUS
// 0 splits every op that can be.
// RUN: %dhir_opt %s %configs/system_config_1_node_2_gpus.json --linalg-to-dhir --distribute-min-work=0 | FileCheck %s --check-prefixes=CHECK,CPUS

// 3 x 2^18 units of work, and 8 KiB for node 0 to receive.
// CHECK-LABEL:  func.func @medium(
// CPUS-COUNT-2:   partitioned = true
// GPUS:           partitioned = false
// GPUS-NOT:       partitioned
// CHECK:          return
func.func @medium(%a: memref<64x64xf32>, %b: memref<64x64xf32>, %out: memref<64x64xf32>) {
  linalg.matmul ins(%a, %b : memref<64x64xf32>, memref<64x64xf32>) outs(%out : memref<64x64xf32>)
  return
}

// A small program of two ops, the second of which reads all rows that the first wrote. While both are split, moving one
// of them to node 0 saves no message: the other still needs, or sends, all rows. Moving both does, so they run there on
// both clusters.
// CHECK-LABEL: func.func @two_small_ops(
// CPUS0-NOT:     partitioned = true
// GPUS-NOT:      partitioned = true
// CHECK:         return
func.func @two_small_ops(%a: memref<6x8xf32>, %b: memref<8x16xf32>, %c: memref<4x6xf32>, %out: memref<4x16xf32>) {
  %t = memref.alloc() : memref<6x16xf32>
  %u = memref.alloc() : memref<4x16xf32>
  linalg.matmul ins(%a, %b : memref<6x8xf32>, memref<8x16xf32>) outs(%t : memref<6x16xf32>)
  linalg.matmul ins(%c, %t : memref<4x6xf32>, memref<6x16xf32>) outs(%u : memref<4x16xf32>)
  memref.copy %u, %out : memref<4x16xf32> to memref<4x16xf32>
  memref.dealloc %t : memref<6x16xf32>
  memref.dealloc %u : memref<4x16xf32>
  return
}

// 3 x 2^24 units, and 128 KiB.
// CHECK-LABEL:   func.func @large(
// CHECK-COUNT-2:   partitioned = true
// CHECK:           return
func.func @large(%a: memref<256x256xf32>, %b: memref<256x256xf32>, %out: memref<256x256xf32>) {
  linalg.matmul ins(%a, %b : memref<256x256xf32>, memref<256x256xf32>) outs(%out : memref<256x256xf32>)
  return
}

// Both products have initialized outputs and 36,864 work units, above the
// CPU entry-snapshot threshold. Switching either one alone leaves a transfer
// of the 16 KiB intermediate. Switching both saves it and leaves only the
// small result to publish. The forced run must still use both logical GPUs.
// RUN: %dhir_opt %s %configs/system_config_1_node_2_gpus.json --linalg-to-dhir --distribute-min-work=0 | FileCheck %s --check-prefix=FORCED
// CHECK-LABEL: func.func @joint_move(
// CPUS0-COUNT-2: partitioned = false
// GPUS-COUNT-2: partitioned = false
// FORCED-LABEL: func.func @joint_move(
// FORCED-COUNT-4: partitioned = true
// CHECK: return
func.func @joint_move(%a: memref<64x3xf32>, %b: memref<3x64xf32>, %c: memref<3x64xf32>, %out: memref<3x64xf32>) {
  %zero = arith.constant 0.0 : f32
  %t = memref.alloc() : memref<64x64xf32>
  %u = memref.alloc() : memref<3x64xf32>
  linalg.fill ins(%zero : f32) outs(%t : memref<64x64xf32>)
  linalg.matmul ins(%a, %b : memref<64x3xf32>, memref<3x64xf32>) outs(%t : memref<64x64xf32>)
  linalg.fill ins(%zero : f32) outs(%u : memref<3x64xf32>)
  linalg.matmul ins(%c, %t : memref<3x64xf32>, memref<64x64xf32>) outs(%u : memref<3x64xf32>)
  memref.copy %u, %out : memref<3x64xf32> to memref<3x64xf32>
  memref.dealloc %t : memref<64x64xf32>
  memref.dealloc %u : memref<3x64xf32>
  return
}
