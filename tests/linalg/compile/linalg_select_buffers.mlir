// REQUIRES: tier0
// DHIR-CATEGORY: partitioning
// Buffers picked by an arith.select or an scf.if are looked through: an op that
// reads one of several constant globals runs on every rank, as if it read one of
// them, and an output that is one of several buffers nothing reads is dead.
// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --distribute-min-work=0 | FileCheck %s

memref.global "private" constant @w0 : memref<4x6xf32> = dense<1.0>
memref.global "private" constant @w1 : memref<4x6xf32> = dense<2.0>
memref.global "private" @w_mutable : memref<4x6xf32> = dense<3.0>

#in = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>

// CHECK-LABEL: func.func @constants(
// CHECK-NOT:     "dhir.task"
// CHECK:         return
func.func @constants(%c: i1, %out: memref<6x4xf32>) {
  %a = memref.get_global @w0 : memref<4x6xf32>
  %b = memref.get_global @w1 : memref<4x6xf32>
  %w = arith.select %c, %a, %b : memref<4x6xf32>
  %t = memref.alloc() : memref<6x4xf32>
  linalg.transpose ins(%w : memref<4x6xf32>) outs(%t : memref<6x4xf32>) permutation = [1, 0]
  memref.copy %t, %out : memref<6x4xf32> to memref<6x4xf32>
  memref.dealloc %t : memref<6x4xf32>
  return
}

// One of the two may be written.
// CHECK-LABEL: func.func @one_mutable(
// CHECK:         "dhir.task"
func.func @one_mutable(%c: i1, %out: memref<6x4xf32>) {
  %a = memref.get_global @w0 : memref<4x6xf32>
  %b = memref.get_global @w_mutable : memref<4x6xf32>
  %w = arith.select %c, %a, %b : memref<4x6xf32>
  %t = memref.alloc() : memref<6x4xf32>
  linalg.transpose ins(%w : memref<4x6xf32>) outs(%t : memref<6x4xf32>) permutation = [1, 0]
  memref.copy %t, %out : memref<6x4xf32> to memref<6x4xf32>
  memref.dealloc %t : memref<6x4xf32>
  return
}

// The indices go to %p or %q, which only deallocs use afterwards.
// CHECK-LABEL: func.func @dead(
// CHECK-COUNT-4: localOutputs = array<i64: 0, 1>
func.func @dead(%x: memref<6x8xf32>, %vals: memref<6xf32>, %c: i1) {
  %p = memref.alloc() : memref<6xi64>
  %q = memref.alloc() : memref<6xi64>
  %zero = arith.constant 0 : i64
  linalg.fill ins(%zero : i64) outs(%p : memref<6xi64>)
  linalg.fill ins(%zero : i64) outs(%q : memref<6xi64>)
  %idx = scf.if %c -> memref<6xi64> {
    scf.yield %p : memref<6xi64>
  } else {
    scf.yield %q : memref<6xi64>
  }
  linalg.generic {indexing_maps = [#in, #row, #row], iterator_types = ["parallel", "reduction"]}
      ins(%x : memref<6x8xf32>) outs(%vals, %idx : memref<6xf32>, memref<6xi64>) {
  ^bb0(%in: f32, %v: f32, %i: i64):
    %j = linalg.index 1 : index
    %ji = arith.index_cast %j : index to i64
    %gt = arith.cmpf ogt, %in, %v : f32
    %nv = arith.select %gt, %in, %v : f32
    %ni = arith.select %gt, %ji, %i : i64
    linalg.yield %nv, %ni : f32, i64
  }
  memref.dealloc %p : memref<6xi64>
  memref.dealloc %q : memref<6xi64>
  return
}

// %q, which the indices may have gone to, is read through another select.
// CHECK-LABEL: func.func @read_through_select(
// CHECK-NOT:     needBroadcast = true
// CHECK:         return
func.func @read_through_select(%x: memref<6x8xf32>, %vals: memref<6xf32>, %out: memref<6xi64>, %c: i1) {
  %p = memref.alloc() : memref<6xi64>
  %q = memref.alloc() : memref<6xi64>
  %zero = arith.constant 0 : i64
  linalg.fill ins(%zero : i64) outs(%p : memref<6xi64>)
  linalg.fill ins(%zero : i64) outs(%q : memref<6xi64>)
  %idx = arith.select %c, %p, %q : memref<6xi64>
  %rest = arith.select %c, %q, %p : memref<6xi64>
  linalg.generic {indexing_maps = [#in, #row, #row], iterator_types = ["parallel", "reduction"]}
      ins(%x : memref<6x8xf32>) outs(%vals, %idx : memref<6xf32>, memref<6xi64>) {
  ^bb0(%in: f32, %v: f32, %i: i64):
    %j = linalg.index 1 : index
    %ji = arith.index_cast %j : index to i64
    %gt = arith.cmpf ogt, %in, %v : f32
    %nv = arith.select %gt, %in, %v : f32
    %ni = arith.select %gt, %ji, %i : i64
    linalg.yield %nv, %ni : f32, i64
  }
  memref.copy %rest, %out : memref<6xi64> to memref<6xi64>
  memref.dealloc %p : memref<6xi64>
  memref.dealloc %q : memref<6xi64>
  return
}
