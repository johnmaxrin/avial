// REQUIRES: tier0
// DHIR-CATEGORY: partitioning
// A linalg op that reads only constant globals (here a weight transpose, as torch-mlir emits for nn.Linear) and
// writes a buffer the function allocates is not turned into a task: like a fill, it runs on every rank, so its
// result is neither gathered nor broadcast. The consumer's tasks read it locally.
// An op that reads a mutable global, a function argument, or its own output is a task as before.
// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --distribute-min-work=0 | FileCheck %s --check-prefix=TASKS
// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi \
// RUN:   | grep -E 'func.func @|mpi.(send|recv)|call @dhir_comm|mlir.addressof @__dhir_node_counts|constant 24 : i64' | FileCheck %s --check-prefix=COMM

memref.global "private" constant @w : memref<4x6xf32> = dense<[
  [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
  [12.0, 13.0, 14.0, 15.0, 16.0, 17.0], [18.0, 19.0, 20.0, 21.0, 22.0, 23.0]]>
memref.global "private" @w_mutable : memref<4x6xf32> = dense<1.0>

// The stage also lowers the ops to loops: the transposes are loops before the first task.
// TASKS-LABEL: func.func @const_weight(
// TASKS-NOT:     "dhir.task"(
// TASKS:         memref.load %{{.*}} : memref<4x6xf32>
// TASKS-NEXT:    memref.store %{{.*}} : memref<6x4xf32>
// TASKS-COUNT-4: "dhir.task"(
// TASKS-NOT:     "dhir.task"(
// TASKS:         return

// TASKS-LABEL: func.func @const_weight_view(
// TASKS-NOT:     "dhir.task"(
// TASKS:         memref.load %{{.*}} : memref<24xf32>
// TASKS-NEXT:    memref.store %{{.*}} : memref<24xf32>
// TASKS-COUNT-4: "dhir.task"(
// TASKS-NOT:     "dhir.task"(
// TASKS:         return

// These are tasks: 4 for the transpose and 4 for the matmul.
// TASKS-LABEL: func.func @mutable_weight(
// TASKS-NOT:     memref.store
// TASKS-COUNT-8: "dhir.task"(
// TASKS-NOT:     "dhir.task"(
// TASKS-LABEL: func.func @arg_weight(
// TASKS-NOT:     memref.store
// TASKS-COUNT-8: "dhir.task"(
// TASKS-NOT:     "dhir.task"(
// TASKS-LABEL: func.func @reads_output(
// TASKS-NOT:     memref.store
// TASKS-COUNT-12: "dhir.task"(
// TASKS-NOT:     "dhir.task"(
// TASKS:         return

// The only communication is the gather of the rows of %out (2x4 of each node) to rank 0.
// COMM-LABEL: func.func @const_weight(
// COMM-NEXT:    addressof @__dhir_node_counts_8_8_8_8 :
// COMM-NEXT:    call @dhir_comm_gather(
// COMM-NEXT:  func.func @const_weight_view(
// COMM-NEXT:    addressof @__dhir_node_counts_8_8_8_8 :
// COMM-NEXT:    call @dhir_comm_gather(
// The rows of the transposed mutable or argument weight (2, 2, 1 and 1 of 6) are sent to every rank first.
// COMM-NEXT:  func.func @mutable_weight(
// COMM-NEXT:    addressof @__dhir_node_counts_8_8_4_4 :
// COMM-NEXT:    call @dhir_comm_allgather(
// COMM-NEXT:    addressof @__dhir_node_counts_8_8_8_8 :
// COMM-NEXT:    call @dhir_comm_gather(
// COMM-NEXT:  func.func @arg_weight(
// COMM-NEXT:    addressof @__dhir_node_counts_8_8_4_4 :
// COMM-NEXT:    call @dhir_comm_allgather(
func.func @const_weight(%x: memref<8x6xf32> {dhir.replicated}, %out: memref<8x4xf32> {dhir.replicated}) {
  %w = memref.get_global @w : memref<4x6xf32>
  %wt = memref.alloc() : memref<6x4xf32>
  linalg.transpose ins(%w : memref<4x6xf32>) outs(%wt : memref<6x4xf32>) permutation = [1, 0]
  linalg.matmul ins(%x, %wt : memref<8x6xf32>, memref<6x4xf32>) outs(%out : memref<8x4xf32>)
  memref.dealloc %wt : memref<6x4xf32>
  return
}

func.func @const_weight_view(%x: memref<8x6xf32> {dhir.replicated}, %out: memref<8x4xf32> {dhir.replicated}) {
  %w = memref.get_global @w : memref<4x6xf32>
  %flat = memref.collapse_shape %w [[0, 1]] : memref<4x6xf32> into memref<24xf32>
  %w2 = memref.alloc() : memref<24xf32>
  linalg.transpose ins(%flat : memref<24xf32>) outs(%w2 : memref<24xf32>) permutation = [0]
  %wt = memref.expand_shape %w2 [[0, 1]] output_shape [6, 4] : memref<24xf32> into memref<6x4xf32>
  linalg.matmul ins(%x, %wt : memref<8x6xf32>, memref<6x4xf32>) outs(%out : memref<8x4xf32>)
  memref.dealloc %w2 : memref<24xf32>
  return
}

func.func @mutable_weight(%x: memref<8x6xf32> {dhir.replicated}, %out: memref<8x4xf32> {dhir.replicated}) {
  %w = memref.get_global @w_mutable : memref<4x6xf32>
  %wt = memref.alloc() : memref<6x4xf32>
  linalg.transpose ins(%w : memref<4x6xf32>) outs(%wt : memref<6x4xf32>) permutation = [1, 0]
  linalg.matmul ins(%x, %wt : memref<8x6xf32>, memref<6x4xf32>) outs(%out : memref<8x4xf32>)
  memref.dealloc %wt : memref<6x4xf32>
  return
}

func.func @arg_weight(%w: memref<4x6xf32> {dhir.replicated}, %x: memref<8x6xf32> {dhir.replicated}, %out: memref<8x4xf32> {dhir.replicated}) {
  %wt = memref.alloc() : memref<6x4xf32>
  linalg.transpose ins(%w : memref<4x6xf32>) outs(%wt : memref<6x4xf32>) permutation = [1, 0]
  linalg.matmul ins(%x, %wt : memref<8x6xf32>, memref<6x4xf32>) outs(%out : memref<8x4xf32>)
  memref.dealloc %wt : memref<6x4xf32>
  return
}

// The body reads its output, which holds what the copy's tasks wrote.
#t = affine_map<(i, j) -> (j, i)>
#id = affine_map<(i, j) -> (i, j)>
func.func @reads_output(%y: memref<6x4xf32>, %x: memref<8x6xf32>, %out: memref<8x4xf32>) {
  %w = memref.get_global @w : memref<4x6xf32>
  %wt = memref.alloc() : memref<6x4xf32>
  linalg.copy ins(%y : memref<6x4xf32>) outs(%wt : memref<6x4xf32>)
  linalg.generic {indexing_maps = [#t, #id], iterator_types = ["parallel", "parallel"]}
      ins(%w : memref<4x6xf32>) outs(%wt : memref<6x4xf32>) {
  ^bb0(%in: f32, %o: f32):
    %s = arith.addf %in, %o : f32
    linalg.yield %s : f32
  }
  linalg.matmul ins(%x, %wt : memref<8x6xf32>, memref<6x4xf32>) outs(%out : memref<8x4xf32>)
  memref.dealloc %wt : memref<6x4xf32>
  return
}
