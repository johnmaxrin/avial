// REQUIRES: tier0
// DHIR-CATEGORY: broadcast-analysis (which readers make a partitioned output need a broadcast; AN-24)
// A partitioned output is broadcast when something reads more of it than each node computed. Readers hidden behind
// a task an earlier op of the loop became, an arith.select, or a loop with unknown effects count; each case has a
// twin whose reader does not touch the output, which must stay without broadcast.
// tests/linalg/handwritten/bcast_missed_readers.mlir runs the first, third and fifth end to end.
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --linalg-to-dhir | FileCheck %s

#id = affine_map<(d0) -> (d0)>

func.func private @tick()

// The first op becomes tasks before the second is converted; on the next iteration it reads all of %buf in its
// body, so the second op's output is broadcast.
// CHECK-LABEL: func.func @loop_reader(
// CHECK-COUNT-4: needBroadcast = false, partitioned = true, repId = 1
// CHECK-COUNT-4: needBroadcast = true, partitioned = true, repId = 2
func.func @loop_reader(%buf: memref<16xf32>, %out: memref<16xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %c15 = arith.constant 15 : index
  scf.for %t = %c0 to %c3 step %c1 {
    linalg.generic {indexing_maps = [#id], iterator_types = ["parallel"]}
        outs(%out : memref<16xf32>) {
    ^bb0(%o: f32):
      %i = linalg.index 0 : index
      %j = arith.subi %c15, %i : index
      %v = memref.load %buf[%j] : memref<16xf32>
      linalg.yield %v : f32
    }
    linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
        ins(%out : memref<16xf32>) outs(%buf : memref<16xf32>) {
    ^bb0(%a: f32, %b: f32):
      %w = arith.addf %a, %a : f32
      linalg.yield %w : f32
    }
  }
  return
}

// The same, but the first op's body reads another buffer.
// CHECK-LABEL: func.func @loop_other(
// CHECK-COUNT-8: needBroadcast = false
// CHECK-NOT:     needBroadcast = true
func.func @loop_other(%buf: memref<16xf32>, %out: memref<16xf32>, %side: memref<16xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %c15 = arith.constant 15 : index
  scf.for %t = %c0 to %c3 step %c1 {
    linalg.generic {indexing_maps = [#id], iterator_types = ["parallel"]}
        outs(%out : memref<16xf32>) {
    ^bb0(%o: f32):
      %i = linalg.index 0 : index
      %j = arith.subi %c15, %i : index
      %v = memref.load %side[%j] : memref<16xf32>
      linalg.yield %v : f32
    }
    linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
        ins(%out : memref<16xf32>) outs(%buf : memref<16xf32>) {
    ^bb0(%a: f32, %b: f32):
      %w = arith.addf %a, %a : f32
      linalg.yield %w : f32
    }
  }
  return
}

// A load through a select that may pick %a.
// CHECK-LABEL: func.func @select_reader(
// CHECK-COUNT-4: needBroadcast = true
func.func @select_reader(%x: memref<16xf32>, %a: memref<16xf32>, %other: memref<16xf32>,
                         %res: memref<1xf32>, %c: i1) {
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%a : memref<16xf32>)
  %s = arith.select %c, %a, %other : memref<16xf32>
  %v = memref.load %s[%c5] : memref<16xf32>
  memref.store %v, %res[%c0] : memref<1xf32>
  return
}

// A select of two other buffers.
// CHECK-LABEL: func.func @select_other(
// CHECK-COUNT-4: needBroadcast = false
// CHECK-NOT:     needBroadcast = true
func.func @select_other(%x: memref<16xf32>, %a: memref<16xf32>, %o1: memref<16xf32>, %o2: memref<16xf32>,
                        %res: memref<1xf32>, %c: i1) {
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%a : memref<16xf32>)
  %s = arith.select %c, %o1, %o2 : memref<16xf32>
  %v = memref.load %s[%c5] : memref<16xf32>
  memref.store %v, %res[%c0] : memref<1xf32>
  return
}

// A load in a loop that also calls a function, so that the loop's effects are unknown.
// CHECK-LABEL: func.func @with_call(
// CHECK-COUNT-4: needBroadcast = true
func.func @with_call(%x: memref<16xf32>, %a: memref<16xf32>, %res: memref<2xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c5 = arith.constant 5 : index
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%a : memref<16xf32>)
  scf.for %t = %c0 to %c2 step %c1 {
    func.call @tick() : () -> ()
    %v = memref.load %a[%c5] : memref<16xf32>
    memref.store %v, %res[%t] : memref<2xf32>
  }
  return
}

// The same loop, using only another buffer.
// CHECK-LABEL: func.func @call_other(
// CHECK-COUNT-4: needBroadcast = false
// CHECK-NOT:     needBroadcast = true
func.func @call_other(%x: memref<16xf32>, %a: memref<16xf32>, %b: memref<16xf32>, %res: memref<2xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c5 = arith.constant 5 : index
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%a : memref<16xf32>)
  scf.for %t = %c0 to %c2 step %c1 {
    func.call @tick() : () -> ()
    %v = memref.load %b[%c5] : memref<16xf32>
    memref.store %v, %res[%t] : memref<2xf32>
  }
  return
}
