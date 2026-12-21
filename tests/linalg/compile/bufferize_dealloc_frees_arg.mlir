// REQUIRES: tier0
// DHIR-CATEGORY: memory
// dhir-bufferize frees a function's buffers after their last use, a call
// included, since a callee never owns its arguments; a function that frees its
// own buffers (memref.dealloc) is left alone. So a call from the first kind to
// one of the second that frees its argument would free the buffer twice: that
// is an error, naming both functions, unless the caller passes one of its own
// arguments, which it does not own and so never frees. A function that passes
// its argument to one that frees it frees it too, whether it is left alone or
// processed. Before per-function deallocation, such a module was skipped whole
// (a leak at worst).
// RUN: %dhir_opt %s --dhir-bufferize --split-input-file --verify-diagnostics | FileCheck %s

func.func @consume(%m: memref<4xf32>) {
  // expected-warning @below {{'consume' frees its own buffers}}
  // expected-note @below {{freed here}}
  memref.dealloc %m : memref<4xf32>
  return
}
func.func @produce() {
  %m = memref.alloc() : memref<4xf32>
  // expected-error @below {{'func.call' op passes a buffer to 'consume', which frees its argument #0, but dhir-bufferize frees the buffers of 'produce' after their last use, a call included, so the buffer would be freed twice: free it in one of the two functions}}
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
  // expected-error @below {{passes a buffer to 'consume_view', which frees its argument #1, but}}
  func.call @consume_view(%n, %m) : (i32, memref<8xf32>) -> ()
  return
}

// -----

// The caller passes its own argument, whose buffer it does not free: fine.
// CHECK-LABEL: func.func @consume_own(
// CHECK:         memref.dealloc %arg0
// CHECK-LABEL: func.func @p(
// CHECK-NEXT:    call @consume_own(%arg0)
// CHECK-NEXT:    %[[V:.*]] = memref.subview %arg1
// CHECK-NEXT:    %[[C:.*]] = memref.cast %[[V]]
// CHECK-NEXT:    call @consume_own(%[[C]])
// CHECK-NEXT:    return
func.func @consume_own(%m: memref<4xf32, strided<[1], offset: ?>>) {
  // expected-warning @below {{'consume_own' frees its own buffers}}
  memref.dealloc %m : memref<4xf32, strided<[1], offset: ?>>
  return
}
func.func @p(%x: memref<4xf32, strided<[1], offset: ?>>, %y: memref<8xf32>) {
  func.call @consume_own(%x) : (memref<4xf32, strided<[1], offset: ?>>) -> ()
  %v = memref.subview %y[4] [4] [1] : memref<8xf32> to memref<4xf32, strided<[1], offset: 4>>
  %c = memref.cast %v : memref<4xf32, strided<[1], offset: 4>> to memref<4xf32, strided<[1], offset: ?>>
  func.call @consume_own(%c) : (memref<4xf32, strided<[1], offset: ?>>) -> ()
  return
}

// -----

// @mid frees a buffer of its own, so it is left alone, and frees its argument
// through @consume.
func.func @consume(%m: memref<4xf32>) {
  // expected-warning @below {{'consume' frees its own buffers}}
  memref.dealloc %m : memref<4xf32>
  return
}
func.func @mid(%m: memref<4xf32>) {
  %b = memref.alloc() : memref<4xf32>
  memref.copy %m, %b : memref<4xf32> to memref<4xf32>
  // expected-warning @below {{'mid' frees its own buffers}}
  memref.dealloc %b : memref<4xf32>
  // expected-note @below {{freed by its call to 'consume'}}
  func.call @consume(%m) : (memref<4xf32>) -> ()
  return
}
func.func @top() {
  %m = memref.alloc() : memref<4xf32>
  // expected-error @below {{'func.call' op passes a buffer to 'mid', which frees its argument #0, but dhir-bufferize frees the buffers of 'top'}}
  func.call @mid(%m) : (memref<4xf32>) -> ()
  return
}

// -----

// @fwd is processed, and may pass its own argument to @consume, but it then
// frees that argument through the call, so @top may not pass it a buffer of
// its own.
func.func @consume(%m: memref<4xf32>) {
  // expected-warning @below {{'consume' frees its own buffers}}
  memref.dealloc %m : memref<4xf32>
  return
}
func.func @fwd(%m: memref<4xf32>) {
  // expected-note @below {{freed by its call to 'consume'}}
  func.call @consume(%m) : (memref<4xf32>) -> ()
  return
}
func.func @top() {
  %m = memref.alloc() : memref<4xf32>
  // expected-error @below {{'func.call' op passes a buffer to 'fwd', which frees its argument #0, but dhir-bufferize frees the buffers of 'top'}}
  func.call @fwd(%m) : (memref<4xf32>) -> ()
  return
}

// -----

// The same through two functions left alone, each defined before its callee.
func.func @chain_top() {
  %m = memref.alloc() : memref<4xf32>
  // expected-error @below {{passes a buffer to 'chain_outer', which frees its argument #1, but}}
  func.call @chain_outer(%m, %m) : (memref<4xf32>, memref<4xf32>) -> ()
  return
}
func.func @chain_outer(%unused: memref<4xf32>, %m: memref<4xf32>) {
  %b = memref.alloc() : memref<4xf32>
  // expected-warning @below {{'chain_outer' frees its own buffers}}
  memref.dealloc %b : memref<4xf32>
  // expected-note @below {{freed by its call to 'chain_mid'}}
  func.call @chain_mid(%m) : (memref<4xf32>) -> ()
  return
}
func.func @chain_mid(%m: memref<4xf32>) {
  %b = memref.alloc() : memref<4xf32>
  // expected-warning @below {{'chain_mid' frees its own buffers}}
  memref.dealloc %b : memref<4xf32>
  func.call @chain_consume(%m) : (memref<4xf32>) -> ()
  return
}
func.func @chain_consume(%m: memref<4xf32>) {
  // expected-warning @below {{'chain_consume' frees its own buffers}}
  memref.dealloc %m : memref<4xf32>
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
