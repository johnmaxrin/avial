// REQUIRES: tier0
// DHIR-CATEGORY: multi-output
// An output that nothing reads after the op that writes it (here the indices
// of a row max whose values alone are used, as torch-mlir emits for softmax)
// is neither gathered nor broadcast. One that is read later, or that the
// function returns through an argument, still is.
// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir | FileCheck %s --check-prefix=TASKS
// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --std-to-dhir --dhir-to-mpi | FileCheck %s

#in = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>
#col = affine_map<(d0, d1) -> (d1)>

// TASKS-LABEL: func.func @dead_indices(
// TASKS-COUNT-4: deadOutputs = array<i64: 1>
// TASKS-LABEL: func.func @read_later(
// TASKS-NOT:     deadOutputs
// TASKS-LABEL: func.func @dead_indices_bcast(
// TASKS-COUNT-4: deadOutputs = array<i64: 1>
// TASKS-NOT:     deadOutputs

// Only the values' rows go to rank 0.
// CHECK-LABEL: func.func @dead_indices(
// CHECK-DAG:     %[[V1:.*]] = memref.subview %arg1[2] [2] [1]
// CHECK-DAG:     %[[V2:.*]] = memref.subview %arg1[4] [1] [1]
// CHECK-DAG:     %[[V3:.*]] = memref.subview %arg1[5] [1] [1]
// CHECK:         mpi.barrier
// CHECK:         mpi.recv(%[[V1]],
// CHECK-NEXT:    } else {
// CHECK-NEXT:      scf.if
// CHECK-NEXT:        mpi.send(%[[V1]],
// CHECK-NEXT:      }
// CHECK:         mpi.recv(%[[V2]],
// CHECK-NEXT:    } else {
// CHECK:         mpi.recv(%[[V3]],
// CHECK-NEXT:    } else {
// CHECK-NEXT:      scf.if
// CHECK-NEXT:        mpi.send(%[[V3]],
// CHECK-NEXT:      }
// CHECK-NOT:     mpi.{{send|recv}}
// CHECK:         memref.dealloc
// CHECK:         return
func.func @dead_indices(%x: memref<6x8xf32>, %vals: memref<6xf32>) {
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

// The indices are copied out afterwards, so they are gathered (and broadcast,
// as the copy reads them whole on every rank).
// CHECK-LABEL: func.func @read_later(
// CHECK:         mpi.barrier
// CHECK-COUNT-6: mpi.recv
// CHECK:         mpi.send({{.*}} : memref<6xi64,
func.func @read_later(%x: memref<6x8xf32>, %vals: memref<6xf32>, %out: memref<6xi64>) {
  %idx = memref.alloc() : memref<6xi64>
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
// CHECK-NOT:     mpi.{{send|recv}}({{.*}}xi64
// CHECK:         mpi.send({{.*}} : memref<6xf32,
// CHECK-NOT:     mpi.{{send|recv}}({{.*}}xi64
// CHECK:         return
func.func @dead_indices_bcast(%x: memref<6x8xf32>, %vals: memref<6xf32>, %out: memref<4x6xf32>) {
  %idx = memref.alloc() : memref<6xi64>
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
