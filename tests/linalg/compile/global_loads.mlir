// REQUIRES: tier0
// DHIR-CATEGORY: depgraph-regression (two memref.get_global ops of one global)
// Every memref.get_global of a global gives the same buffer. So a task that
// reads a mutable global depends on one that wrote it, and gets all the rows it
// reads, also when each names the global through its own get_global. Before, the
// two were taken for different buffers: the tasks ran at the same time, without
// a broadcast between them.
// tests/linalg/handwritten/global_loop_store.mlir runs such a program end to end.
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --linalg-to-dhir --distribute-min-work=0 | FileCheck %s --check-prefix=TASKS
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --mpi-impl=openmpi --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s

memref.global "private" @state : memref<8xf32> = dense<0.0>
memref.global "private" @other : memref<8xf32> = dense<0.0>

// The second op's tasks run in a level of their own, after the broadcast of
// what the first's wrote.
// TASKS-LABEL: func.func @same(
// TASKS-COUNT-2: needBroadcast = true
// TASKS-COUNT-2: needBroadcast = false
// CHECK-LABEL: func.func @same(
// CHECK:         arith.addf
// CHECK-NOT:     memref.load {{.*}} : memref<8xf32>
// The entry descriptor may alias the global. Complete both contributions
// in order before any task consumes the reverse-indexed global.
// CHECK:         call @dhir_comm_bcast(
// CHECK:         arith.addf
// CHECK-NOT:     memref.load {{.*}} : memref<8xf32>
// CHECK:         call @dhir_comm_bcast(
// CHECK:         memref.load {{.*}} : memref<8xf32>
// CHECK:         mpi.barrier
// CHECK:         return
#id = affine_map<(i) -> (i)>
func.func @same(%x: memref<8xf32>, %out: memref<8xf32>) {
  %c7 = arith.constant 7 : index
  %w = memref.get_global @state : memref<8xf32>
  linalg.add ins(%x, %x : memref<8xf32>, memref<8xf32>) outs(%w : memref<8xf32>)
  %r = memref.get_global @state : memref<8xf32>
  linalg.generic {indexing_maps = [#id], iterator_types = ["parallel"]} outs(%out : memref<8xf32>) {
  ^bb0(%o: f32):
    %i = linalg.index 0 : index
    %j = arith.subi %c7, %i : index
    %v = memref.load %r[%j] : memref<8xf32>
    linalg.yield %v : f32
  }
  return
}

// Use distinct globals for all four buffers. Two function arguments could
// alias and would impose a separate ordering obligation between the tasks.
memref.global "private" @input : memref<8xf32> = dense<1.0>
memref.global "private" @output : memref<8xf32> = dense<0.0>
// Another global is another buffer: one level, no broadcast.
// TASKS-LABEL: func.func @different(
// TASKS-NOT:     needBroadcast = true
// CHECK-LABEL: func.func @different(
// CHECK:         arith.addf
// CHECK-NOT:     {{mpi\.|call}}
// CHECK:         memref.load {{.*}} : memref<8xf32>
// CHECK:         mpi.barrier
func.func @different() {
  %x = memref.get_global @input : memref<8xf32>
  %out = memref.get_global @output : memref<8xf32>
  %c7 = arith.constant 7 : index
  %w = memref.get_global @state : memref<8xf32>
  linalg.add ins(%x, %x : memref<8xf32>, memref<8xf32>) outs(%w : memref<8xf32>)
  %r = memref.get_global @other : memref<8xf32>
  linalg.generic {indexing_maps = [#id], iterator_types = ["parallel"]} outs(%out : memref<8xf32>) {
  ^bb0(%o: f32):
    %i = linalg.index 0 : index
    %j = arith.subi %c7, %i : index
    %v = memref.load %r[%j] : memref<8xf32>
    linalg.yield %v : f32
  }
  return
}
