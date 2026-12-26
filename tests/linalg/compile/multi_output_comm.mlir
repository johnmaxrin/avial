// REQUIRES: tier0
// DHIR-CATEGORY: multi-output
// Every output of a task is communicated: a two-output linalg.generic (row max
// and its argmax) split over 4 nodes gathers both outputs' rows, and gives them
// to every node when a later op reads them whole.
// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi --skip-mpi-init | FileCheck %s

#in = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>
#col = affine_map<(d0, d1) -> (d1)>

// CHECK-LABEL: func.func @argmax_rows(
// All 6 rows of each output go to rank 0: 2, 2, 1 and 1 of the nodes.
// CHECK:         %[[V:.*]] = memref.subview %arg1[0] [6] [1]
// CHECK-NEXT:    memref.extract_aligned_pointer_as_index %[[V]]
// CHECK:         arith.constant 4 : i64
// CHECK-NEXT:    llvm.mlir.addressof @__dhir_node_counts_2_2_1_1 :
// CHECK:         call @dhir_comm_gather(
// CHECK-NOT:     call
// CHECK:         %[[I:.*]] = memref.subview %arg2[0] [6] [1]
// CHECK-NEXT:    memref.extract_aligned_pointer_as_index %[[I]]
// CHECK:         arith.constant 8 : i64
// CHECK-NEXT:    llvm.mlir.addressof @__dhir_node_counts_2_2_1_1 :
// CHECK:         call @dhir_comm_gather(
// CHECK-NOT:     {{call|mpi\.(send|recv)}}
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

// The consumer reads all of vals and idx on every node.
// CHECK-LABEL: func.func @argmax_rows_bcast(
// CHECK-NOT:     call @dhir_comm
// CHECK:         memref.extract_aligned_pointer_as_index %{{.*}} : memref<6xf32,
// CHECK:         call @dhir_comm_allgather(
// CHECK-NOT:     call
// CHECK:         memref.extract_aligned_pointer_as_index %{{.*}} : memref<6xi64,
// CHECK:         call @dhir_comm_allgather(
// CHECK-NOT:     call
// CHECK:         call @dhir_comm_gather(
// CHECK-NOT:     {{call|mpi\.(send|recv)}}
// CHECK:         mpi.barrier
func.func @argmax_rows_bcast(%x: memref<6x8xf32> {dhir.replicated}, %vals: memref<6xf32> {dhir.replicated}, %idx: memref<6xi64> {dhir.replicated},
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
