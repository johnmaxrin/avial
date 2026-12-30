// REQUIRES: tier0
// DHIR-CATEGORY: mpi-lowering
// Each level's outputs move in one collective call per buffer: an all-gather of
// the nodes' rows if later tasks need them on every node, else a gather to node
// 0. Before, every node sent its rows to node 0, which then sent the whole
// buffer to one node after another, and every level ended with a barrier.
// RUN: split-file %s %t
// RUN: %dhir_opt %t/chain.mlir %configs/system_config_3_cpu.json --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s --implicit-check-not=mpi.barrier --implicit-check-not="mpi.{{send|recv}}"
// RUN: %dhir_opt %t/chain.mlir %configs/system_config_1_cpu.json --linalg-to-dhir --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=ONE --implicit-check-not=dhir_comm --implicit-check-not="mpi.{{send|recv}}"
// RUN: %dhir_opt %t/dynamic.mlir %configs/system_config_3_cpu.json --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=DYN --implicit-check-not="mpi.{{send|recv}}"
// RUN: not %dhir_opt %t/symbol.mlir %configs/system_config_3_cpu.json --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=SYMBOL
// RUN: not %dhir_opt %t/too_many.mlir %configs/system_config_3_cpu.json --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=MANY

// 5 rows of 4 on 3 nodes.
// CHECK-DAG:   llvm.mlir.global internal constant @__dhir_node_counts_8_8_4(dense<[8, 8, 4]> : tensor<3xi64>)
// CHECK-DAG:   func.func private @dhir_comm_allgather(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i32)
// CHECK-LABEL: func.func @chain(
// CHECK-SAME:    %[[A:.*]]: memref<5x5xf32> {dhir.replicated}, %[[B:.*]]: memref<5x4xf32> {dhir.replicated}, %[[T:.*]]: memref<5x4xf32>, %[[O:.*]]: memref<5x4xf32> {dhir.replicated})
// CHECK:         call @buildRankNodeMaps(%{{.*}}, %{{.*}}, %[[RANKS:[a-z0-9_]+]])
// The add on each node, then all of %t everywhere.
// CHECK-COUNT-3: scf.if
// CHECK:         %[[ALL:.*]] = memref.subview %[[T]][0, 0] [5, 4] [1, 1]
// CHECK:         %[[ADDR:.*]] = memref.extract_aligned_pointer_as_index %[[ALL]]
// CHECK:         %[[INT:.*]] = arith.index_cast %[[ADDR]] : index to i64
// CHECK:         %[[DATA:.*]] = llvm.inttoptr %[[INT]]
// CHECK:         %[[BYTES:.*]] = arith.constant 4 : i64
// CHECK:         %[[COUNTS:.*]] = llvm.mlir.addressof @__dhir_node_counts_8_8_4
// CHECK:         %[[NODES:.*]] = arith.constant 3 : i32
// CHECK:         call @dhir_comm_allgather(%[[DATA]], %[[BYTES]], %[[COUNTS]], %[[RANKS]], %[[NODES]])
// CHECK-NOT:     call
// The matmul on each node, then all of %o on node 0.
// CHECK-COUNT-3: scf.if
// CHECK-NOT:     call
// CHECK:         memref.subview %[[O]][0, 0] [5, 4] [1, 1]
// CHECK:         call @dhir_comm_gather(
// CHECK-NOT:     call
// CHECK:         mpi.barrier
// CHECK-NEXT:    return

// One node has everything already.
// ONE-LABEL: func.func @chain(
// ONE:         mpi.barrier
// ONE-NEXT:    return

// A full row cover with runtime width uses the checked row collective.
// A layout with unknown strides still requires a contiguity check.
// DYN-LABEL:   func.func @dynamic(
// The peer loop bound comes from %b, not %t. The checkpoint cannot
// prove a full overwrite of %t, so preserve holes before sending the rows.
// DYN: memref.copy %arg1, %[[OLD:.*]] :
// DYN: memref.extract_aligned_pointer_as_index %[[OLD]]
// DYN: call @dhir_comm_bcast(
// DYN-NOT: call @dhir_comm_bcast(
// DYN: call @dhir_comm_allgather_rows(
// DYN-NOT:     call
// The matmul's result has a static shape.
// DYN:         call @dhir_comm_gather(
// DYN-NOT:     call
// DYN-LABEL:   func.func @dynamic_layout(
// DYN:         memref.extract_strided_metadata
// DYN:         call @dhir_comm_check_contiguous(
// DYN-NOT:     call
// DYN:         call @dhir_comm_allgather(

// SYMBOL: error: the module already has a symbol 'dhir_comm_allgather' that is not a func.func declaration of type
// MANY: error: MPI transfer of 'memref<{{.*}}>', which has more elements than an MPI count (int32) can hold

//--- chain.mlir
func.func @chain(%a: memref<5x5xf32> {dhir.replicated}, %b: memref<5x4xf32> {dhir.replicated}, %t: memref<5x4xf32>, %o: memref<5x4xf32> {dhir.replicated}) {
  linalg.add ins(%b, %b : memref<5x4xf32>, memref<5x4xf32>) outs(%t : memref<5x4xf32>)
  linalg.matmul ins(%a, %t : memref<5x5xf32>, memref<5x4xf32>) outs(%o : memref<5x4xf32>)
  return
}

//--- dynamic.mlir
#in = affine_map<(i, j) -> (i, j)>
#rev = affine_map<(i, j) -> (j, i)>
func.func @dynamic(%b: memref<5x?xf32> {dhir.replicated}, %t: memref<5x?xf32>, %o: memref<5x5xf32> {dhir.replicated}) {
  linalg.generic {indexing_maps = [#in, #in], iterator_types = ["parallel", "parallel"]}
      ins(%b : memref<5x?xf32>) outs(%t : memref<5x?xf32>) {
  ^bb0(%x: f32, %out: f32):
    linalg.yield %x : f32
  }
  linalg.matmul indexing_maps = [affine_map<(i, j, k) -> (i, k)>, affine_map<(i, j, k) -> (j, k)>, affine_map<(i, j, k) -> (i, j)>]
      ins(%t, %t : memref<5x?xf32>, memref<5x?xf32>) outs(%o : memref<5x5xf32>)
  return
}

func.func @dynamic_layout(%b: memref<5x5xf32> {dhir.replicated}, %t: memref<5x5xf32, strided<[?, ?], offset: ?>>, %o: memref<5x5xf32> {dhir.replicated}) {
  linalg.add ins(%b, %b : memref<5x5xf32>, memref<5x5xf32>) outs(%t : memref<5x5xf32, strided<[?, ?], offset: ?>>)
  linalg.matmul ins(%b, %t : memref<5x5xf32>, memref<5x5xf32, strided<[?, ?], offset: ?>>) outs(%o : memref<5x5xf32>)
  return
}

//--- symbol.mlir
func.func private @dhir_comm_allgather(i32)
func.func @chain(%a: memref<5x5xf32> {dhir.replicated}, %b: memref<5x4xf32> {dhir.replicated}, %t: memref<5x4xf32>, %o: memref<5x4xf32> {dhir.replicated}) {
  linalg.add ins(%b, %b : memref<5x4xf32>, memref<5x4xf32>) outs(%t : memref<5x4xf32>)
  linalg.matmul ins(%a, %t : memref<5x5xf32>, memref<5x4xf32>) outs(%o : memref<5x4xf32>)
  return
}

//--- too_many.mlir
func.func @add(%a: memref<3x2147483648xf32>, %o: memref<3x2147483648xf32>) {
  linalg.add ins(%a, %a : memref<3x2147483648xf32>, memref<3x2147483648xf32>) outs(%o : memref<3x2147483648xf32>)
  return
}
