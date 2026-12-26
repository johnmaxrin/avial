// REQUIRES: tier0
// DHIR-CATEGORY: multi-output
// An output that nothing reads after the op that writes it (here the indices
// of a row max whose values alone are used, as torch-mlir emits for softmax)
// is neither gathered nor broadcast. One of which a later op reads more on some
// node than that node wrote, or that the function returns through an argument,
// still is.
// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --distribute-min-work=0 | FileCheck %s --check-prefix=TASKS
// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s

#in = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>
#col = affine_map<(d0, d1) -> (d1)>

// TASKS-LABEL: func.func @dead_indices(
// TASKS-COUNT-4: localOutputs = array<i64: 0, 1>
// TASKS-LABEL: func.func @read_later(
// TASKS-COUNT-4: localOutputs = array<i64: 0, 1>
// TASKS-NOT:     needBroadcast = true
// TASKS-LABEL: func.func @dead_indices_bcast(
// TASKS-COUNT-4: localOutputs = array<i64: 0, 1>
// TASKS-NOT:     needBroadcast = true
// Only the values' rows go to rank 0.
// CHECK-LABEL: func.func @dead_indices(
// CHECK-NOT:     call @dhir_comm
// CHECK:         %[[V:.*]] = memref.subview %arg1[0] [6] [1]
// CHECK-NEXT:    memref.extract_aligned_pointer_as_index %[[V]]
// CHECK:         call @dhir_comm_gather(
// CHECK-NOT:     {{call|mpi\.(send|recv)}}
// CHECK:         memref.dealloc
// CHECK:         return
func.func @dead_indices(%x: memref<6x8xf32> {dhir.replicated}, %vals: memref<6xf32> {dhir.replicated}) {
  %zero = arith.constant 0 : i64
  %idx = memref.alloc() : memref<6xi64>
  linalg.fill ins(%zero : i64) outs(%idx : memref<6xi64>)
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
  memref.dealloc %idx : memref<6xi64>
  return
}

// The indices are copied out afterwards, which reads them whole on every rank,
// so all ranks get them. The values, which only the caller reads, go to rank 0.
// CHECK-LABEL: func.func @read_later(
// CHECK:         memref.extract_aligned_pointer_as_index %{{.*}} : memref<6xf32,
// CHECK:         call @dhir_comm_gather(
// CHECK:         memref.extract_aligned_pointer_as_index %{{.*}} : memref<6xi64,
// CHECK:         call @dhir_comm_allgather(
// CHECK:         memref.copy
func.func @read_later(%x: memref<6x8xf32>, %vals: memref<6xf32>, %out: memref<6xi64>) {
  %idx = memref.alloc() : memref<6xi64>
  %zero = arith.constant 0 : i64
  linalg.fill ins(%zero : i64) outs(%idx : memref<6xi64>)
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
  memref.copy %idx, %out : memref<6xi64> to memref<6xi64>
  return
}

// The values are read whole by the next op, so they are broadcast; the dead
// indices are not.
// CHECK-LABEL: func.func @dead_indices_bcast(
// CHECK-NOT:     {{(extract_aligned_pointer_as_index|mpi\.(send|recv)).*xi64}}
// CHECK:         memref.extract_aligned_pointer_as_index %{{.*}} : memref<6xf32,
// CHECK:         call @dhir_comm_allgather(
// CHECK-NOT:     {{(extract_aligned_pointer_as_index|mpi\.(send|recv)).*xi64}}
// CHECK:         return
func.func @dead_indices_bcast(%x: memref<6x8xf32> {dhir.replicated}, %vals: memref<6xf32> {dhir.replicated}, %out: memref<4x6xf32> {dhir.replicated}) {
  %idx = memref.alloc() : memref<6xi64>
  %zero = arith.constant 0 : i64
  linalg.fill ins(%zero : i64) outs(%idx : memref<6xi64>)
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
  linalg.generic {indexing_maps = [#col, #in], iterator_types = ["parallel", "parallel"]}
      ins(%vals : memref<6xf32>) outs(%out : memref<4x6xf32>) {
  ^bb0(%v: f32, %o: f32):
    linalg.yield %v : f32
  }
  return
}
