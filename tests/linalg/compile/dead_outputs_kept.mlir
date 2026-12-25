// REQUIRES: tier0
// DHIR-CATEGORY: multi-output
// linalg-to-dhir marks an output local only when no node reads more of it after
// the op that writes it than it wrote itself. These outputs are sent on: the
// buffer is read through a view afterwards, or its address escapes before the
// producer. An unpartitioned task's dead output is marked like a partitioned
// one's.
// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --distribute-min-work=0 | FileCheck %s

#in = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>

func.func private @sink(index)

// The next iteration's producer reads the indices the last one wrote, but each
// node only those of its own rows.
// CHECK-LABEL: func.func @in_loop(
// CHECK-COUNT-4: localOutputs = array<i64: 1>
// CHECK-NOT:     localOutputs
// CHECK-LABEL: func.func @read_through_view(
func.func @in_loop(%x: memref<6x8xf32>, %vals: memref<6xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %idx = memref.alloc() : memref<6xi64>
  %zero = arith.constant 0 : i64
  linalg.fill ins(%zero : i64) outs(%idx : memref<6xi64>)
  scf.for %it = %c0 to %c2 step %c1 {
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
  }
  memref.dealloc %idx : memref<6xi64>
  return
}

// A view taken before the producer is read after it.
// CHECK-NOT:     localOutputs
// CHECK-LABEL: func.func @escapes_before(
func.func @read_through_view(%x: memref<6x8xf32>, %vals: memref<6xf32>) -> i64 {
  %c0 = arith.constant 0 : index
  %idx = memref.alloc() : memref<6xi64>
  %zero = arith.constant 0 : i64
  linalg.fill ins(%zero : i64) outs(%idx : memref<6xi64>)
  %head = memref.subview %idx[0] [2] [1] : memref<6xi64> to memref<2xi64, strided<[1]>>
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
  %first = memref.load %head[%c0] : memref<2xi64, strided<[1]>>
  memref.dealloc %idx : memref<6xi64>
  return %first : i64
}

// The buffer's address is taken before the producer and used after it.
// CHECK-NOT:     localOutputs
// CHECK-LABEL: func.func @unpartitioned(
func.func @escapes_before(%x: memref<6x8xf32>, %vals: memref<6xf32>) {
  %idx = memref.alloc() : memref<6xi64>
  %zero = arith.constant 0 : i64
  linalg.fill ins(%zero : i64) outs(%idx : memref<6xi64>)
  %addr = memref.extract_aligned_pointer_as_index %idx : memref<6xi64> -> index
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
  func.call @sink(%addr) : (index) -> ()
  memref.dealloc %idx : memref<6xi64>
  return
}

// One row: a single unpartitioned task, whose indices are dead.
// CHECK:         localOutputs = array<i64: 1>
// CHECK-SAME:      name = "unpartitioned"
// CHECK-NOT:     "dhir.task"
// CHECK:         return
func.func @unpartitioned(%x: memref<1x8xf32>, %vals: memref<1xf32>) {
  %idx = memref.alloc() : memref<1xi64>
  %zero = arith.constant 0 : i64
  linalg.fill ins(%zero : i64) outs(%idx : memref<1xi64>)
  linalg.generic {indexing_maps = [#in, #row, #row], iterator_types = ["parallel", "reduction"]}
      ins(%x : memref<1x8xf32>) outs(%vals, %idx : memref<1xf32>, memref<1xi64>) {
  ^bb0(%in: f32, %v: f32, %i: i64):
    %j = linalg.index 1 : index
    %ji = arith.index_cast %j : index to i64
    %gt = arith.cmpf ogt, %in, %v : f32
    %nv = arith.select %gt, %in, %v : f32
    %ni = arith.select %gt, %ji, %i : i64
    linalg.yield %nv, %ni : f32, i64
  }
  memref.dealloc %idx : memref<1xi64>
  return
}
