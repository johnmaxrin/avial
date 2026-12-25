// REQUIRES: tier0
// DHIR-CATEGORY: constant-folding
// dhir-fold-constant-transposes transposes constant weights at compile time (torch-mlir transposes the weight of every
// linear layer), so that no rank does it at run time. A constant that something else uses stays as it is: the program
// would hold it twice.
// RUN: %dhir_opt %s --dhir-fold-constant-transposes | FileCheck %s
// dhir-bufferize runs it: the program holds only the transposed weight, and nothing is left to compute.
// RUN: %dhir_opt %s --dhir-bufferize | FileCheck %s --check-prefix=BUF

// CHECK-LABEL: func.func @weight
// CHECK-NOT:     linalg.transpose
// CHECK:         %[[W:.*]] = arith.constant dense<{{\[\[}}1.000000e+00, 4.000000e+00], [2.000000e+00, 5.000000e+00], [3.000000e+00, 6.000000e+00]]> : tensor<3x2xf32>
// CHECK-NOT:     linalg.transpose
// CHECK:         linalg.matmul ins(%{{.*}}, %[[W]] : tensor<4x3xf32>, tensor<3x2xf32>)

// BUF-NOT: memref<2x3xf32>
// BUF:     memref.global "private" constant @{{.*}} : memref<3x2xf32> = dense<{{\[\[}}1.000000e+00, 4.000000e+00],
// BUF-LABEL: func.func @weight
// BUF-NOT:     linalg.transpose
// BUF:         linalg.matmul
func.func @weight(%x: tensor<4x3xf32>, %init: tensor<4x2xf32>) -> tensor<4x2xf32> {
  %w = arith.constant dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]> : tensor<2x3xf32>
  %e = tensor.empty() : tensor<3x2xf32>
  %t = linalg.transpose ins(%w : tensor<2x3xf32>) outs(%e : tensor<3x2xf32>) permutation = [1, 0]
  %r = linalg.matmul ins(%x, %t : tensor<4x3xf32>, tensor<3x2xf32>) outs(%init : tensor<4x2xf32>) -> tensor<4x2xf32>
  return %r : tensor<4x2xf32>
}

// A resource, as torch-mlir writes weights: 1 2 3 / 4 5 6 becomes 1 4 / 2 5 / 3 6 (at the end of the output).
// CHECK-LABEL: func.func @resource
// CHECK:         %[[W:.*]] = arith.constant dense_resource<w_transposed> : tensor<3x2xf32>
// CHECK:         return %[[W]]
func.func @resource() -> tensor<3x2xf32> {
  %w = arith.constant dense_resource<w> : tensor<2x3xf32>
  %e = tensor.empty() : tensor<3x2xf32>
  %t = linalg.transpose ins(%w : tensor<2x3xf32>) outs(%e : tensor<3x2xf32>) permutation = [1, 0]
  return %t : tensor<3x2xf32>
}

// result[i, j, k] = w[j, k, i], by a linalg.generic.
// CHECK-LABEL: func.func @three_dims
// CHECK-DAG:     %[[A:.*]] = arith.constant dense<{{\[\[\[}}0, 2, 4], [6, 8, 10]], {{\[\[}}1, 3, 5], [7, 9, 11]]]> : tensor<2x2x3xi32>
// CHECK:         return %[[A]]
#in = affine_map<(i, j, k) -> (j, k, i)>
#out = affine_map<(i, j, k) -> (i, j, k)>
func.func @three_dims() -> tensor<2x2x3xi32> {
  %w = arith.constant dense<[[[0, 1], [2, 3], [4, 5]], [[6, 7], [8, 9], [10, 11]]]> : tensor<2x3x2xi32>
  %e = tensor.empty() : tensor<2x2x3xi32>
  %t = linalg.generic {indexing_maps = [#in, #out], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%w : tensor<2x3x2xi32>) outs(%e : tensor<2x2x3xi32>) {
  ^bb0(%x: i32, %o: i32):
    linalg.yield %x : i32
  } -> tensor<2x2x3xi32>
  return %t : tensor<2x2x3xi32>
}

// A transpose of the folded result, which gives w back.
// CHECK-LABEL: func.func @twice
// CHECK-NOT:     linalg.transpose
// CHECK:         arith.constant dense<{{\[\[}}1, 2, 3], [4, 5, 6]]> : tensor<2x3xi16>
// CHECK-NOT:     linalg.transpose
// CHECK:         return
func.func @twice() -> tensor<2x3xi16> {
  %w = arith.constant dense<[[1, 2, 3], [4, 5, 6]]> : tensor<2x3xi16>
  %e = tensor.empty() : tensor<3x2xi16>
  %t = linalg.transpose ins(%w : tensor<2x3xi16>) outs(%e : tensor<3x2xi16>) permutation = [1, 0]
  %e2 = tensor.empty() : tensor<2x3xi16>
  %t2 = linalg.transpose ins(%t : tensor<3x2xi16>) outs(%e2 : tensor<2x3xi16>) permutation = [1, 0]
  return %t2 : tensor<2x3xi16>
}

// CHECK-LABEL: func.func @splat
// CHECK-NOT:     linalg.transpose
// CHECK:         arith.constant dense<2.500000e+00> : tensor<3x2xf64>
func.func @splat() -> tensor<3x2xf64> {
  %w = arith.constant dense<2.5> : tensor<2x3xf64>
  %e = tensor.empty() : tensor<3x2xf64>
  %t = linalg.transpose ins(%w : tensor<2x3xf64>) outs(%e : tensor<3x2xf64>) permutation = [1, 0]
  return %t : tensor<3x2xf64>
}

// The weight is also used as it is.
// CHECK-LABEL: func.func @shared
// CHECK:         linalg.transpose
func.func @shared() -> (tensor<2x3xf32>, tensor<3x2xf32>) {
  %w = arith.constant dense<[[1.5, 2.5, 3.5], [4.5, 5.5, 6.5]]> : tensor<2x3xf32>
  %e = tensor.empty() : tensor<3x2xf32>
  %t = linalg.transpose ins(%w : tensor<2x3xf32>) outs(%e : tensor<3x2xf32>) permutation = [1, 0]
  return %w, %t : tensor<2x3xf32>, tensor<3x2xf32>
}

// The same, through two arith.constant ops of one value, of which bufferization makes one global.
// CHECK-LABEL: func.func @shared_value
// CHECK:         linalg.transpose
func.func @shared_value() -> (tensor<2x3xf32>, tensor<3x2xf32>) {
  %w = arith.constant dense_resource<tied> : tensor<2x3xf32>
  %w2 = arith.constant dense_resource<tied> : tensor<2x3xf32>
  %e = tensor.empty() : tensor<3x2xf32>
  %t = linalg.transpose ins(%w : tensor<2x3xf32>) outs(%e : tensor<3x2xf32>) permutation = [1, 0]
  return %w2, %t : tensor<2x3xf32>, tensor<3x2xf32>
}

// Not a constant, not only a transpose, and a broadcast, which would make the constant larger.
// CHECK-LABEL: func.func @not_folded
// CHECK:         linalg.transpose
// CHECK:         arith.addf
// CHECK:         linalg.broadcast
func.func @not_folded(%x: tensor<2x3xf32>) -> (tensor<3x2xf32>, tensor<3x2xf32>, tensor<4x3xf32>) {
  %w = arith.constant dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 7.0]]> : tensor<2x3xf32>
  %b = arith.constant dense<[1.0, 2.0, 3.0]> : tensor<3xf32>
  %e = tensor.empty() : tensor<3x2xf32>
  %t = linalg.transpose ins(%x : tensor<2x3xf32>) outs(%e : tensor<3x2xf32>) permutation = [1, 0]
  %g = linalg.generic {indexing_maps = [affine_map<(i, j) -> (j, i)>, affine_map<(i, j) -> (i, j)>],
                       iterator_types = ["parallel", "parallel"]}
      ins(%w : tensor<2x3xf32>) outs(%e : tensor<3x2xf32>) {
  ^bb0(%in: f32, %o: f32):
    %s = arith.addf %in, %in : f32
    linalg.yield %s : f32
  } -> tensor<3x2xf32>
  %e2 = tensor.empty() : tensor<4x3xf32>
  %c = linalg.broadcast ins(%b : tensor<3xf32>) outs(%e2 : tensor<4x3xf32>) dimensions = [0]
  return %t, %g, %c : tensor<3x2xf32>, tensor<3x2xf32>, tensor<4x3xf32>
}

// CHECK: w_transposed: "0x040000000000803F0000804000000040{{0000A040000040400000C040}}"

{-#
  dialect_resources: {
    builtin: {
      w: "0x040000000000803F0000004000004040000080400000A0400000C040",
      tied: "0x040000000000803F0000004000004040000080400000A0400000C040"
    }
  }
#-}
