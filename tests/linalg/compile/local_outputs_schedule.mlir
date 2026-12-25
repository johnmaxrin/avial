// REQUIRES: tier0
// DHIR-CATEGORY: linalg-partitioning (linalg ops in a dhir.schedule)
// The readers of what an op writes are searched in all of its schedule, as in all of a function. Before, only its parent
// was searched, here the loop: node 0 did not get the rows that it sums after the loop, nor the nodes those that the next
// iteration reads.
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --linalg-to-dhir --distribute-min-work=0 | FileCheck %s

// CHECK:         scheduleName = "sum_after_loop"
// CHECK:         scf.for
// CHECK-COUNT-4: needBroadcast = false
// CHECK-NOT:     localOutputs
// CHECK:         name = "unpartitioned"
"dhir.schedule"() <{scheduleName = "sum_after_loop", inputs = [{name = "a", type = memref<8x4xf32>}, {name = "sum", type = memref<f32>}]}> ({
^bb0(%a: memref<8x4xf32>, %sum: memref<f32>):
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %t = memref.alloc() : memref<8x4xf32>
  %zero = arith.constant 0.0 : f32
  linalg.fill ins(%zero : f32) outs(%t : memref<8x4xf32>)
  scf.for %i = %c0 to %c4 step %c1 {
    linalg.add ins(%t, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%t : memref<8x4xf32>)
  }
  linalg.reduce { arith.addf } ins(%t : memref<8x4xf32>) outs(%sum : memref<f32>) dimensions = [0, 1]
  memref.dealloc %t : memref<8x4xf32>
  "dhir.yield"() : () -> ()
}) : () -> ()

// CHECK:         scheduleName = "next_iteration"
// CHECK:         scf.for
// CHECK-COUNT-4: localOutputs = array<i64: 0>
// CHECK-COUNT-4: needBroadcast = true
"dhir.schedule"() <{scheduleName = "next_iteration", inputs = [{name = "a", type = memref<8x4xf32>}, {name = "m", type = memref<8x8xf32>}]}> ({
^bb0(%a: memref<8x4xf32>, %m: memref<8x8xf32>):
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %t = memref.alloc() : memref<8x4xf32>
  %u = memref.alloc() : memref<8x4xf32>
  %zero = arith.constant 0.0 : f32
  linalg.fill ins(%zero : f32) outs(%t : memref<8x4xf32>)
  linalg.fill ins(%zero : f32) outs(%u : memref<8x4xf32>)
  scf.for %i = %c0 to %c4 step %c1 {
    linalg.matmul ins(%m, %t : memref<8x8xf32>, memref<8x4xf32>) outs(%u : memref<8x4xf32>)
    linalg.add ins(%u, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%t : memref<8x4xf32>)
  }
  memref.dealloc %t : memref<8x4xf32>
  memref.dealloc %u : memref<8x4xf32>
  "dhir.yield"() : () -> ()
}) : () -> ()
