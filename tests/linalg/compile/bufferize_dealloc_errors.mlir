// REQUIRES: tier0
// DHIR-CATEGORY: memory
// dhir-bufferize refuses to guess who owns a buffer a declared function
// returns, and leaves a function that frees its own buffers alone.
// RUN: %dhir_opt %s --dhir-bufferize --split-input-file --verify-diagnostics | FileCheck %s

func.func private @ext(tensor<4xf32>) -> tensor<4xf32>
func.func @calls_ext(%a: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{'func.call' op takes a buffer from the declared function 'ext', which dhir-bufferize cannot free without knowing whether the caller owns it; pass it through a memref argument instead}}
  %r = func.call @ext(%a) : (tensor<4xf32>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}

// -----

// A declared function that returns nothing is fine.
// CHECK-LABEL: func.func @calls_sink(
// CHECK:         call @sink(
func.func private @sink(memref<4xf32>)
func.func @calls_sink(%a: memref<4xf32>) {
  func.call @sink(%a) : (memref<4xf32>) -> ()
  return
}

// -----

// CHECK-LABEL: func.func @frees_itself(
// CHECK:         %[[T:.*]] = memref.alloc()
// CHECK:         memref.copy %[[T]], %arg1
// CHECK-NEXT:    memref.dealloc %[[T]]
// CHECK-NEXT:    return
func.func @frees_itself(%a: memref<16xf32>, %o: memref<16xf32>) {
  %t = memref.alloc() : memref<16xf32>
  linalg.add ins(%a, %a : memref<16xf32>, memref<16xf32>) outs(%t : memref<16xf32>)
  memref.copy %t, %o : memref<16xf32> to memref<16xf32>
  // expected-warning @below {{'frees_itself' frees its own buffers; dhir-bufferize leaves deallocation in it to the function}}
  memref.dealloc %t : memref<16xf32>
  return
}
