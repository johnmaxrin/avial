// REQUIRES: tier0
// DHIR-CATEGORY: elementwise-fusion
// dhir-fuse-elementwise merges an elementwise op into the op that reads its result, so that a chain of them (in
// torch-mlir's output, a batch norm and a ReLU are five) is one task, and one GPU kernel. It does so only if no element
// is computed twice and the ops are split along the same dimension as before.
// RUN: %dhir_opt %s --dhir-fuse-elementwise | FileCheck %s
// dhir-bufferize runs it, unless told not to.
// RUN: %dhir_opt %s --dhir-bufferize | FileCheck %s --check-prefix=BUF
// RUN: %dhir_opt %s --dhir-bufferize=fuse-elementwise=false | FileCheck %s --check-prefix=OFF
// The batch_matmul of @attention is still split over the 4 nodes, 2 of its 8 batches each.
// RUN: %dhir_opt %s --pass-pipeline='builtin.module(dhir-bufferize,dhir-attach-topology{config=%config_4_cpu mpi-impl=openmpi},dhir-pipeline{linalg-to-dhir distribute-min-work=0 task-parallel-loops=false})' | FileCheck %s --check-prefix=SPLIT

#id1 = affine_map<(i) -> (i)>
#id = affine_map<(i, j) -> (i, j)>
#row = affine_map<(i, j) -> (i)>
#col = affine_map<(i, j) -> (j)>
#swap = affine_map<(i, j) -> (j, i)>
#first = affine_map<(i, j) -> (i, 0)>
#id3 = affine_map<(i, j, k) -> (i, j, k)>

// CHECK-LABEL: func.func @chain
// CHECK:         linalg.generic
// CHECK:           arith.addf
// CHECK-NEXT:      math.exp
// CHECK-NEXT:      arith.mulf
// CHECK-NEXT:      linalg.yield
// CHECK-NOT:     linalg.generic
// CHECK:         return

// BUF-LABEL: func.func @chain
// BUF-COUNT-1: linalg.generic
// BUF-NOT:     linalg.generic
// BUF:         return

// OFF-LABEL: func.func @chain
// OFF-COUNT-3: linalg.generic
// OFF:         return
func.func @chain(%x: tensor<8x4xf32>, %bias: tensor<4xf32>) -> tensor<8x4xf32> {
  %e = tensor.empty() : tensor<8x4xf32>
  %0 = linalg.generic {indexing_maps = [#id, #col, #id], iterator_types = ["parallel", "parallel"]}
      ins(%x, %bias : tensor<8x4xf32>, tensor<4xf32>) outs(%e : tensor<8x4xf32>) {
  ^bb0(%a: f32, %b: f32, %o: f32):
    %r = arith.addf %a, %b : f32
    linalg.yield %r : f32
  } -> tensor<8x4xf32>
  %1 = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%0 : tensor<8x4xf32>) outs(%e : tensor<8x4xf32>) {
  ^bb0(%a: f32, %o: f32):
    %r = math.exp %a : f32
    linalg.yield %r : f32
  } -> tensor<8x4xf32>
  %2 = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%1, %x : tensor<8x4xf32>, tensor<8x4xf32>) outs(%e : tensor<8x4xf32>) {
  ^bb0(%a: f32, %b: f32, %o: f32):
    %r = arith.mulf %a, %b : f32
    linalg.yield %r : f32
  } -> tensor<8x4xf32>
  return %2 : tensor<8x4xf32>
}

// The sum of each row reads each element once and is split along the rows too.
// CHECK-LABEL: func.func @into_reduction
// CHECK:         linalg.generic
// CHECK-SAME:      iterator_types = ["parallel", "reduction"]
// CHECK:           math.exp
// CHECK-NEXT:      arith.addf
// CHECK-NOT:     linalg.generic
// CHECK:         return
func.func @into_reduction(%x: tensor<8x4xf32>, %init: tensor<8xf32>) -> tensor<8xf32> {
  %e = tensor.empty() : tensor<8x4xf32>
  %0 = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%x : tensor<8x4xf32>) outs(%e : tensor<8x4xf32>) {
  ^bb0(%a: f32, %o: f32):
    %r = math.exp %a : f32
    linalg.yield %r : f32
  } -> tensor<8x4xf32>
  %1 = linalg.generic {indexing_maps = [#id, #row], iterator_types = ["parallel", "reduction"]}
      ins(%0 : tensor<8x4xf32>) outs(%init : tensor<8xf32>) {
  ^bb0(%a: f32, %o: f32):
    %r = arith.addf %a, %o : f32
    linalg.yield %r : f32
  } -> tensor<8xf32>
  return %1 : tensor<8xf32>
}

// Both readers would compute the exp.
// CHECK-LABEL: func.func @two_readers
// CHECK-COUNT-3: linalg.generic
// CHECK:         return
func.func @two_readers(%x: tensor<8xf32>) -> (tensor<8xf32>, tensor<8xf32>) {
  %e = tensor.empty() : tensor<8xf32>
  %0 = linalg.generic {indexing_maps = [#id1, #id1], iterator_types = ["parallel"]}
      ins(%x : tensor<8xf32>) outs(%e : tensor<8xf32>) {
  ^bb0(%a: f32, %o: f32):
    %r = math.exp %a : f32
    linalg.yield %r : f32
  } -> tensor<8xf32>
  %1 = linalg.generic {indexing_maps = [#id1, #id1], iterator_types = ["parallel"]}
      ins(%0 : tensor<8xf32>) outs(%e : tensor<8xf32>) {
  ^bb0(%a: f32, %o: f32):
    %r = arith.negf %a : f32
    linalg.yield %r : f32
  } -> tensor<8xf32>
  %2 = linalg.generic {indexing_maps = [#id1, #id1], iterator_types = ["parallel"]}
      ins(%0 : tensor<8xf32>) outs(%e : tensor<8xf32>) {
  ^bb0(%a: f32, %o: f32):
    %r = arith.mulf %a, %a : f32
    linalg.yield %r : f32
  } -> tensor<8xf32>
  return %1, %2 : tensor<8xf32>, tensor<8xf32>
}

// The exp of each row would be computed 64 times.
// CHECK-LABEL: func.func @broadcast
// CHECK-COUNT-2: linalg.generic
// CHECK:         return
func.func @broadcast(%x: tensor<8x1xf32>, %y: tensor<8x64xf32>) -> tensor<8x64xf32> {
  %e0 = tensor.empty() : tensor<8x1xf32>
  %e1 = tensor.empty() : tensor<8x64xf32>
  %0 = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%x : tensor<8x1xf32>) outs(%e0 : tensor<8x1xf32>) {
  ^bb0(%a: f32, %o: f32):
    %r = math.exp %a : f32
    linalg.yield %r : f32
  } -> tensor<8x1xf32>
  %1 = linalg.generic {indexing_maps = [#first, #id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%0, %y : tensor<8x1xf32>, tensor<8x64xf32>) outs(%e1 : tensor<8x64xf32>) {
  ^bb0(%a: f32, %b: f32, %o: f32):
    %r = arith.mulf %a, %b : f32
    linalg.yield %r : f32
  } -> tensor<8x64xf32>
  return %1 : tensor<8x64xf32>
}

// The exp is split along the rows of %x and its reader along the columns: fused, each node would need columns of %x.
// CHECK-LABEL: func.func @other_split
// CHECK-COUNT-2: linalg.generic
// CHECK:         return
func.func @other_split(%x: tensor<8x4xf32>) -> tensor<4x8xf32> {
  %e0 = tensor.empty() : tensor<8x4xf32>
  %e1 = tensor.empty() : tensor<4x8xf32>
  %0 = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%x : tensor<8x4xf32>) outs(%e0 : tensor<8x4xf32>) {
  ^bb0(%a: f32, %o: f32):
    %r = math.exp %a : f32
    linalg.yield %r : f32
  } -> tensor<8x4xf32>
  %1 = linalg.generic {indexing_maps = [#swap, #id], iterator_types = ["parallel", "parallel"]}
      ins(%0 : tensor<8x4xf32>) outs(%e1 : tensor<4x8xf32>) {
  ^bb0(%a: f32, %o: f32):
    %r = arith.negf %a : f32
    linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %1 : tensor<4x8xf32>
}

// An embedding reads its whole table, not one element of it.
// CHECK-LABEL: func.func @embedding
// CHECK-COUNT-2: linalg.generic
// CHECK:         return
func.func @embedding(%ids: tensor<8xi64>, %table: tensor<100xf32>) -> tensor<8xf32> {
  %e = tensor.empty() : tensor<8xf32>
  %0 = linalg.generic {indexing_maps = [#id1, #id1], iterator_types = ["parallel"]}
      ins(%ids : tensor<8xi64>) outs(%e : tensor<8xf32>) {
  ^bb0(%a: i64, %o: f32):
    %i = arith.index_cast %a : i64 to index
    %r = tensor.extract %table[%i] : tensor<100xf32>
    linalg.yield %r : f32
  } -> tensor<8xf32>
  %1 = linalg.generic {indexing_maps = [#id1, #id1], iterator_types = ["parallel"]}
      ins(%0 : tensor<8xf32>) outs(%e : tensor<8xf32>) {
  ^bb0(%a: f32, %o: f32):
    %r = arith.negf %a : f32
    linalg.yield %r : f32
  } -> tensor<8xf32>
  return %1 : tensor<8xf32>
}

// linalg-fuse-elementwise-ops moves the reshape down, which leaves 2 batches to split, and computes the exp in the
// matmul, 64 times for each element.
// CHECK-LABEL: func.func @attention
// CHECK:         tensor.collapse_shape
// CHECK:         linalg.generic
// CHECK:           math.exp
// CHECK-NEXT:      arith.mulf
// CHECK-NEXT:      linalg.yield
// CHECK-NOT:     linalg.generic
// CHECK:         linalg.batch_matmul

// SPLIT-LABEL: @attention
// SPLIT-DAG: name = "0"{{.*}}outRanges = array<i64: 0, 2>
// SPLIT-DAG: name = "1"{{.*}}outRanges = array<i64: 2, 4>
// SPLIT-DAG: name = "2"{{.*}}outRanges = array<i64: 4, 6>
// SPLIT-DAG: name = "3"{{.*}}outRanges = array<i64: 6, 8>
func.func @attention(%x: tensor<2x4x64x64xf32>, %y: tensor<8x64x64xf32>,
                     %init: tensor<8x64x64xf32>) -> tensor<8x64x64xf32> {
  %e = tensor.empty() : tensor<8x64x64xf32>
  %c = tensor.collapse_shape %x [[0, 1], [2], [3]] : tensor<2x4x64x64xf32> into tensor<8x64x64xf32>
  %0 = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%c : tensor<8x64x64xf32>) outs(%e : tensor<8x64x64xf32>) {
  ^bb0(%a: f32, %o: f32):
    %r = math.exp %a : f32
    linalg.yield %r : f32
  } -> tensor<8x64x64xf32>
  %1 = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%0 : tensor<8x64x64xf32>) outs(%e : tensor<8x64x64xf32>) {
  ^bb0(%a: f32, %o: f32):
    %r = arith.mulf %a, %a : f32
    linalg.yield %r : f32
  } -> tensor<8x64x64xf32>
  %2 = linalg.batch_matmul ins(%1, %y : tensor<8x64x64xf32>, tensor<8x64x64xf32>)
      outs(%init : tensor<8x64x64xf32>) -> tensor<8x64x64xf32>
  return %2 : tensor<8x64x64xf32>
}
