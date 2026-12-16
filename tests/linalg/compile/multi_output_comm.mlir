// REQUIRES: tier0
// DHIR-CATEGORY: multi-output
// Every output of a task is communicated: a two-output linalg.generic (row max
// and its argmax) split over 4 nodes sends and receives both outputs' rows of
// each non-root task, and broadcasts both when a later op reads them whole.
// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --std-to-dhir --dhir-to-mpi --skip-mpi-init | FileCheck %s

#in = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>
#col = affine_map<(d0, d1) -> (d1)>

// CHECK-LABEL: func.func @argmax_rows(
// CHECK-DAG:     %[[V1:.*]] = memref.subview %arg1[2] [2] [1]
// CHECK-DAG:     %[[I1:.*]] = memref.subview %arg2[2] [2] [1]
// CHECK-DAG:     %[[V2:.*]] = memref.subview %arg1[4] [1] [1]
// CHECK-DAG:     %[[I2:.*]] = memref.subview %arg2[4] [1] [1]
// CHECK-DAG:     %[[V3:.*]] = memref.subview %arg1[5] [1] [1]
// CHECK-DAG:     %[[I3:.*]] = memref.subview %arg2[5] [1] [1]
// CHECK:         mpi.barrier
// Node 0's rows stay where they are; each other node's go to rank 0.
// CHECK-NOT:     mpi.{{send|recv}}
// CHECK:         scf.if
// CHECK-NEXT:      mpi.recv(%[[V1]],
// CHECK-NEXT:      mpi.recv(%[[I1]],
// CHECK-NEXT:    } else {
// CHECK-NEXT:      scf.if
// CHECK-NEXT:        mpi.send(%[[V1]],
// CHECK-NEXT:        mpi.send(%[[I1]],
// CHECK:         scf.if
// CHECK-NEXT:      mpi.recv(%[[V2]],
// CHECK-NEXT:      mpi.recv(%[[I2]],
// CHECK-NEXT:    } else {
// CHECK-NEXT:      scf.if
// CHECK-NEXT:        mpi.send(%[[V2]],
// CHECK-NEXT:        mpi.send(%[[I2]],
// CHECK:         scf.if
// CHECK-NEXT:      mpi.recv(%[[V3]],
// CHECK-NEXT:      mpi.recv(%[[I3]],
// CHECK-NEXT:    } else {
// CHECK-NEXT:      scf.if
// CHECK-NEXT:        mpi.send(%[[V3]],
// CHECK-NEXT:        mpi.send(%[[I3]],
// CHECK-NOT:     mpi.{{send|recv}}
// CHECK:         mpi.barrier
// CHECK-NEXT:    return
func.func @argmax_rows(%x: memref<6x8xf32>, %vals: memref<6xf32>, %idx: memref<6xi64>) {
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
  return
}

// The consumer reads all of vals and idx on every node, so after the gather
// rank 0 broadcasts both whole (the rows of each buffer are merged into one
// region).
// CHECK-LABEL: func.func @argmax_rows_bcast(
// CHECK:         mpi.barrier
// CHECK-COUNT-12: mpi.{{send|recv}}
// CHECK-NOT:     mpi.{{send|recv}}
// CHECK:         scf.for
// CHECK:           mpi.send({{.*}} : memref<6xf32,
// CHECK:         } else {
// CHECK-NEXT:      mpi.recv({{.*}} : memref<6xf32,
// CHECK-NOT:     mpi.{{send|recv}}
// CHECK:         scf.for
// CHECK:           mpi.send({{.*}} : memref<6xi64,
// CHECK:         } else {
// CHECK-NEXT:      mpi.recv({{.*}} : memref<6xi64,
// CHECK:         mpi.barrier
func.func @argmax_rows_bcast(%x: memref<6x8xf32>, %vals: memref<6xf32>, %idx: memref<6xi64>,
                             %out: memref<4x6xf32>) {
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
  linalg.generic {indexing_maps = [#col, #col, #in], iterator_types = ["parallel", "parallel"]}
      ins(%vals, %idx : memref<6xf32>, memref<6xi64>) outs(%out : memref<4x6xf32>) {
  ^bb0(%v: f32, %i: i64, %o: f32):
    %if = arith.sitofp %i : i64 to f32
    %s = arith.addf %v, %if : f32
    linalg.yield %s : f32
  }
  return
}
