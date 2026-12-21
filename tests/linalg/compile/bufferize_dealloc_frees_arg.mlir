// REQUIRES: tier0
// DHIR-CATEGORY: memory
// dhir-bufferize frees a function's buffers after their last use, a call
// included, since a callee never owns its arguments; a function that frees its
// own buffers (memref.dealloc) is left alone. So a call from the first kind to
// one of the second that frees its argument would free the buffer twice: that
// is an error, naming both functions. Before per-function deallocation, such a
// module was skipped whole (a leak at worst).
// RUN: %dhir_opt %s --dhir-bufferize --split-input-file --verify-diagnostics | FileCheck %s

func.func @consume(%m: memref<4xf32>) {
  // expected-warning @below {{'consume' frees its own buffers}}
  // expected-note @below {{freed here}}
  memref.dealloc %m : memref<4xf32>
  return
}
func.func @produce() {
  %m = memref.alloc() : memref<4xf32>
  // expected-error @below {{'func.call' op passes a buffer to 'consume', which frees its argument #0 itself, but dhir-bufferize frees the buffers of 'produce' after their last use, a call included, so the buffer would be freed twice: free it in one of the two functions}}
  func.call @consume(%m) : (memref<4xf32>) -> ()
  return
}

// -----

// Freeing a view of an argument (here a cast of a subview of it) frees the
// argument's buffer.
func.func @consume_view(%n: i32, %m: memref<8xf32>) {
  %v = memref.subview %m[0] [8] [1] : memref<8xf32> to memref<8xf32, strided<[1]>>
  %c = memref.cast %v : memref<8xf32, strided<[1]>> to memref<?xf32, strided<[1]>>
  // expected-warning @below {{'consume_view' frees its own buffers}}
  // expected-note @below {{freed here}}
  memref.dealloc %c : memref<?xf32, strided<[1]>>
  return
}
func.func @produce_view(%n: i32) {
  %m = memref.alloc() : memref<8xf32>
  // expected-error @below {{passes a buffer to 'consume_view', which frees its argument #1 itself}}
  func.call @consume_view(%n, %m) : (i32, memref<8xf32>) -> ()
  return
}

// -----

// A function that frees an argument is fine when no processed function calls
// it (here, only the program's driver would), and one that frees only buffers
// it allocates is fine to call. A function left alone keeps its memref.realloc:
// expand-realloc, which emits no dealloc, would leak the old buffer.
// CHECK-LABEL: func.func @frees_arg(
// CHECK:         memref.dealloc %arg0
// CHECK-LABEL: func.func @frees_own(
// CHECK:         %[[A:.*]] = memref.alloc()
// CHECK:         %[[R:.*]] = memref.realloc %[[A]]
// CHECK-NEXT:    call @sink(%[[R]])
// CHECK-NEXT:    memref.dealloc %[[R]]
// CHECK-LABEL: func.func @calls_frees_own(
// CHECK:         %[[M:.*]] = memref.alloc()
// CHECK:         call @frees_own(%[[M]])
// CHECK:         memref.dealloc %[[M]]
func.func @frees_arg(%m: memref<4xf32>) {
  // expected-warning @below {{'frees_arg' frees its own buffers}}
  memref.dealloc %m : memref<4xf32>
  return
}
func.func private @sink(memref<8xf32>)
func.func @frees_own(%m: memref<4xf32>) {
  %a = memref.alloc() : memref<4xf32>
  memref.copy %m, %a : memref<4xf32> to memref<4xf32>
  %r = memref.realloc %a : memref<4xf32> to memref<8xf32>
  func.call @sink(%r) : (memref<8xf32>) -> ()
  // expected-warning @below {{'frees_own' frees its own buffers}}
  memref.dealloc %r : memref<8xf32>
  return
}
func.func @calls_frees_own() {
  %m = memref.alloc() : memref<4xf32>
  func.call @frees_own(%m) : (memref<4xf32>) -> ()
  return
}
