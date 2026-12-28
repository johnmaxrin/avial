// REQUIRES: tier1, mpi
// DHIR-CATEGORY: elementwise-fusion (compile/fuse_elementwise.mlir checks which ops are fused).
// Three elementwise ops that become one, one that is fused into a sum of each row, and one that is not fused, as its
// reader is split along the other dimension. 10 rows do not divide evenly over 3 or 4 ranks.
// RUN: %run_mpi %s --driver %S/fuse_elementwise_driver.c --np 1
// RUN: %run_mpi %s --driver %S/fuse_elementwise_driver.c --np 2
// RUN: %run_mpi %s --driver %S/fuse_elementwise_driver.c --np 3
// RUN: %run_mpi %s --driver %S/fuse_elementwise_driver.c --np 4 --config %config_4_costs

#id = affine_map<(i, j) -> (i, j)>
#row = affine_map<(i, j) -> (i)>
#col = affine_map<(i, j) -> (j)>
#swap = affine_map<(i, j) -> (j, i)>

func.func @fuse_elementwise(%x: tensor<10x6xf32>, %b: tensor<6xf32>)
    -> (tensor<10x6xf32>, tensor<10xf32>, tensor<6x10xf32>) {
  %zero = arith.constant 0.0 : f32
  %one = arith.constant 1.0 : f32
  %three = arith.constant 3.0 : f32
  %e = tensor.empty() : tensor<10x6xf32>

  // chain[i, j] = (x[i, j] + b[j])^2 - 1
  %sum = linalg.generic {indexing_maps = [#id, #col, #id], iterator_types = ["parallel", "parallel"]}
      ins(%x, %b : tensor<10x6xf32>, tensor<6xf32>) outs(%e : tensor<10x6xf32>) {
  ^bb0(%p: f32, %q: f32, %o: f32):
    %r = arith.addf %p, %q : f32
    linalg.yield %r : f32
  } -> tensor<10x6xf32>
  %square = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%sum : tensor<10x6xf32>) outs(%e : tensor<10x6xf32>) {
  ^bb0(%p: f32, %o: f32):
    %r = arith.mulf %p, %p : f32
    linalg.yield %r : f32
  } -> tensor<10x6xf32>
  %chain = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%square : tensor<10x6xf32>) outs(%e : tensor<10x6xf32>) {
  ^bb0(%p: f32, %o: f32):
    %r = arith.subf %p, %one : f32
    linalg.yield %r : f32
  } -> tensor<10x6xf32>

  // rows[i] = sum over j of x[i, j] * b[j]
  %product = linalg.generic {indexing_maps = [#id, #col, #id], iterator_types = ["parallel", "parallel"]}
      ins(%x, %b : tensor<10x6xf32>, tensor<6xf32>) outs(%e : tensor<10x6xf32>) {
  ^bb0(%p: f32, %q: f32, %o: f32):
    %r = arith.mulf %p, %q : f32
    linalg.yield %r : f32
  } -> tensor<10x6xf32>
  %er = tensor.empty() : tensor<10xf32>
  %init = linalg.fill ins(%zero : f32) outs(%er : tensor<10xf32>) -> tensor<10xf32>
  %rows = linalg.generic {indexing_maps = [#id, #row], iterator_types = ["parallel", "reduction"]}
      ins(%product : tensor<10x6xf32>) outs(%init : tensor<10xf32>) {
  ^bb0(%p: f32, %o: f32):
    %r = arith.addf %p, %o : f32
    linalg.yield %r : f32
  } -> tensor<10xf32>

  // swapped[j, i] = 3 * x[i, j] + chain[i, j]
  %triple = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%x : tensor<10x6xf32>) outs(%e : tensor<10x6xf32>) {
  ^bb0(%p: f32, %o: f32):
    %r = arith.mulf %p, %three : f32
    linalg.yield %r : f32
  } -> tensor<10x6xf32>
  %es = tensor.empty() : tensor<6x10xf32>
  %swapped = linalg.generic {indexing_maps = [#swap, #swap, #id], iterator_types = ["parallel", "parallel"]}
      ins(%triple, %chain : tensor<10x6xf32>, tensor<10x6xf32>) outs(%es : tensor<6x10xf32>) {
  ^bb0(%p: f32, %q: f32, %o: f32):
    %r = arith.addf %p, %q : f32
    linalg.yield %r : f32
  } -> tensor<6x10xf32>
  return %chain, %rows, %swapped : tensor<10x6xf32>, tensor<10xf32>, tensor<6x10xf32>
}
