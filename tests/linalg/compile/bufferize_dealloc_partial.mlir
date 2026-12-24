// REQUIRES: tier0
// DHIR-CATEGORY: memory
// dhir-bufferize decides per function: one that frees buffers itself
// (memref.dealloc, which buffer-deallocation-pipeline rejects) is left alone,
// with a warning, and the module's other functions still get their buffers
// freed. One such function used to make it skip the whole module, so @leaks
// kept its allocation (tests/linalg/handwritten/dealloc_partial.mlir runs it).
// RUN: %dhir_opt %s --dhir-bufferize --verify-diagnostics | FileCheck %s
// Its last pass alone does the same.
// RUN: %dhir_opt %s --dhir-deallocate-buffers --verify-diagnostics | FileCheck %s

// CHECK-LABEL: func.func @frees(
// CHECK:         %[[A:.*]] = memref.alloc()
// CHECK-NEXT:    memref.copy %[[A]], %arg0
// CHECK-NEXT:    memref.dealloc %[[A]]
// CHECK-NEXT:    return
func.func @frees(%out: memref<4xf32>) {
  %a = memref.alloc() : memref<4xf32>
  memref.copy %a, %out : memref<4xf32> to memref<4xf32>
  // expected-warning @below {{'frees' frees its own buffers; dhir-bufferize leaves deallocation in it to the function}}
  memref.dealloc %a : memref<4xf32>
  return
}

// CHECK-LABEL: func.func @leaks(
// CHECK:         %[[B:.*]] = memref.alloc()
// CHECK-NEXT:    memref.copy %[[B]], %arg0
// CHECK-NEXT:    memref.dealloc %[[B]]
// CHECK-NEXT:    return
func.func @leaks(%out: memref<4xf32>) {
  %b = memref.alloc() : memref<4xf32>
  memref.copy %b, %out : memref<4xf32> to memref<4xf32>
  return
}
