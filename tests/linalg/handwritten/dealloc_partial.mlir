// REQUIRES: tier1, mpi
// DHIR-CATEGORY: memory (a function that frees its own buffers does not stop dhir-bufferize freeing the others').
// dealloc_repeat.mlir plus one never-called function that frees its own buffer. That memref.dealloc made
// dhir-bufferize skip buffer-deallocation-pipeline for the whole module, so @mm_relu_add leaked its three
// 16 KiB buffers on every call (max RSS grew by about 16 MiB over the driver's calls). dhir-bufferize now
// decides per function.
// RUN: %run_mpi %s --driver %S/dealloc_repeat_driver.c  --np 4 --config %config_4_cpu 2>&1 | FileCheck %s
// CHECK: warning: 'frees_itself' frees its own buffers; dhir-bufferize leaves deallocation in it to the function
// CHECK: PASS

#id = affine_map<(i, j) -> (i, j)>

// out = relu(matmul(a, b)) + a, with two intermediate tensors.
func.func @mm_relu_add(%a: tensor<64x64xf32>, %b: tensor<64x64xf32>) -> tensor<64x64xf32> {
  %zero = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<64x64xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e : tensor<64x64xf32>) -> tensor<64x64xf32>
  %mm = linalg.matmul ins(%a, %b : tensor<64x64xf32>, tensor<64x64xf32>) outs(%init : tensor<64x64xf32>) -> tensor<64x64xf32>
  %e2 = tensor.empty() : tensor<64x64xf32>
  %relu = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%mm : tensor<64x64xf32>) outs(%e2 : tensor<64x64xf32>) {
  ^bb0(%x: f32, %y: f32):
    %m = arith.maximumf %x, %zero : f32
    linalg.yield %m : f32
  } -> tensor<64x64xf32>
  %e3 = tensor.empty() : tensor<64x64xf32>
  %sum = linalg.add ins(%relu, %a : tensor<64x64xf32>, tensor<64x64xf32>) outs(%e3 : tensor<64x64xf32>) -> tensor<64x64xf32>
  return %sum : tensor<64x64xf32>
}

// An unrelated, never-called function that frees its own buffer.
func.func @frees_itself(%out: memref<4xf32>) {
  %c0 = arith.constant 0 : index
  %one = arith.constant 1.0 : f32
  %t = memref.alloc() : memref<4xf32>
  memref.store %one, %t[%c0] : memref<4xf32>
  %v = memref.load %t[%c0] : memref<4xf32>
  memref.store %v, %out[%c0] : memref<4xf32>
  memref.dealloc %t : memref<4xf32>
  return
}
