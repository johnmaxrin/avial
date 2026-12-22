// REQUIRES: tier0
// DHIR-CATEGORY: memory
// What frees one of several buffers, picked by an arith.select or an scf.if,
// may free any of them: a function that does so with an argument frees it, and a
// caller whose buffers dhir-bufferize frees may not pass it one of those.
// Before, only an argument freed directly or through a view counted, and the
// caller's buffer was freed twice.
// bufferize_dealloc_frees_arg.mlir has the cases with a single buffer.
// RUN: %dhir_opt %s --dhir-bufferize --split-input-file --verify-diagnostics | FileCheck %s

func.func @free_one(%a: memref<4xf32>, %b: memref<4xf32>, %c: i1) {
  %s = arith.select %c, %a, %b : memref<4xf32>
  // expected-warning @below {{'free_one' frees its own buffers}}
  // expected-note @below {{freed here}}
  memref.dealloc %s : memref<4xf32>
  return
}
func.func @caller(%x: memref<4xf32>, %c: i1) {
  %t = memref.alloc() : memref<4xf32>
  // expected-error @below {{'func.call' op passes a buffer to 'free_one', which frees its argument #0, but dhir-bufferize frees the buffers of 'caller' after their last use, a call included, so the buffer would be freed twice}}
  func.call @free_one(%t, %x, %c) : (memref<4xf32>, memref<4xf32>, i1) -> ()
  return
}

// -----

func.func @free_if(%a: memref<4xf32>, %b: memref<4xf32>, %c: i1) {
  %s = scf.if %c -> memref<4xf32> {
    scf.yield %a : memref<4xf32>
  } else {
    scf.yield %b : memref<4xf32>
  }
  // expected-warning @below {{'free_if' frees its own buffers}}
  // expected-note @below {{freed here}}
  memref.dealloc %s : memref<4xf32>
  return
}
func.func @caller_if(%x: memref<4xf32>, %c: i1) {
  %t = memref.alloc() : memref<4xf32>
  // expected-error @below {{passes a buffer to 'free_if', which frees its argument #1, but}}
  func.call @free_if(%x, %t, %c) : (memref<4xf32>, memref<4xf32>, i1) -> ()
  return
}

// -----

// @fwd passes on either of its arguments, so it frees both through the call.
func.func @free_one(%a: memref<4xf32>, %b: memref<4xf32>, %c: i1) {
  %s = arith.select %c, %a, %b : memref<4xf32>
  // expected-warning @below {{'free_one' frees its own buffers}}
  memref.dealloc %s : memref<4xf32>
  return
}
func.func @fwd(%a: memref<4xf32>, %b: memref<4xf32>, %x: memref<4xf32>, %c: i1) {
  %s = arith.select %c, %a, %b : memref<4xf32>
  // expected-note @below {{freed by its call to 'free_one'}}
  func.call @free_one(%s, %x, %c) : (memref<4xf32>, memref<4xf32>, i1) -> ()
  return
}
func.func @top(%x: memref<4xf32>, %c: i1) {
  %t = memref.alloc() : memref<4xf32>
  // expected-error @below {{passes a buffer to 'fwd', which frees its argument #1, but}}
  func.call @fwd(%x, %t, %x, %c) : (memref<4xf32>, memref<4xf32>, memref<4xf32>, i1) -> ()
  return
}

// -----

// The operand is the caller's own buffer or its argument: when it is the
// former, it is freed twice.
func.func @consume(%m: memref<4xf32>) {
  // expected-warning @below {{'consume' frees its own buffers}}
  // expected-note @below {{freed here}}
  memref.dealloc %m : memref<4xf32>
  return
}
func.func @own_or_argument(%x: memref<4xf32>, %c: i1) {
  %t = memref.alloc() : memref<4xf32>
  %s = arith.select %c, %t, %x : memref<4xf32>
  // expected-error @below {{passes a buffer to 'consume', which frees its argument #0, but}}
  func.call @consume(%s) : (memref<4xf32>) -> ()
  return
}

// -----

// An operand that cannot be traced may be a buffer of the caller.
func.func @consume(%m: memref<4xf32>) {
  // expected-warning @below {{'consume' frees its own buffers}}
  // expected-note @below {{freed here}}
  memref.dealloc %m : memref<4xf32>
  return
}
func.func @loop_result(%x: memref<4xf32>, %y: memref<4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %r:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%p = %x, %q = %y) -> (memref<4xf32>, memref<4xf32>) {
    memref.copy %p, %q : memref<4xf32> to memref<4xf32>
    scf.yield %q, %p : memref<4xf32>, memref<4xf32>
  }
  // expected-error @below {{passes a buffer to 'consume', which frees its argument #0, but}}
  func.call @consume(%r#0) : (memref<4xf32>) -> ()
  return
}

// -----

// Accepted: the caller passes on what can only be its own arguments, which it
// never frees, and frees the buffer it allocates once.
func.func @free_one(%a: memref<4xf32>, %b: memref<4xf32>, %c: i1) {
  %s = arith.select %c, %a, %b : memref<4xf32>
  // expected-warning @below {{'free_one' frees its own buffers}}
  memref.dealloc %s : memref<4xf32>
  return
}
// CHECK-LABEL: func.func @pass_on(
// CHECK:         %[[T:.*]] = memref.alloc()
// CHECK:         %[[S:.*]] = arith.select %arg2, %arg0, %arg1
// CHECK:         call @free_one(%[[S]], %arg0, %arg2)
// CHECK-NOT:     memref.dealloc
// CHECK:         memref.dealloc %[[T]]
// CHECK-NOT:     memref.dealloc
// CHECK:         return
func.func private @use(memref<4xf32>)
func.func @pass_on(%x: memref<4xf32>, %y: memref<4xf32>, %c: i1) {
  %t = memref.alloc() : memref<4xf32>
  func.call @use(%t) : (memref<4xf32>) -> ()
  %s = arith.select %c, %x, %y : memref<4xf32>
  func.call @free_one(%s, %x, %c) : (memref<4xf32>, memref<4xf32>, i1) -> ()
  return
}

// -----

// Accepted: @free_own picks among buffers it allocates, so it frees none of its
// arguments.
func.func private @use(memref<4xf32>)
func.func @free_own(%m: memref<4xf32>, %c: i1) {
  %a = memref.alloc() : memref<4xf32>
  %b = memref.alloc() : memref<4xf32>
  %s = arith.select %c, %a, %b : memref<4xf32>
  %o = arith.select %c, %b, %a : memref<4xf32>
  memref.copy %m, %s : memref<4xf32> to memref<4xf32>
  // expected-warning @below {{'free_own' frees its own buffers}}
  memref.dealloc %s : memref<4xf32>
  memref.dealloc %o : memref<4xf32>
  return
}
// CHECK-LABEL: func.func @calls_free_own(
// CHECK:         %[[M:.*]] = memref.alloc()
// CHECK:         call @free_own(%[[M]], %arg0)
// CHECK:         memref.dealloc %[[M]]
func.func @calls_free_own(%c: i1) {
  %m = memref.alloc() : memref<4xf32>
  func.call @use(%m) : (memref<4xf32>) -> ()
  func.call @free_own(%m, %c) : (memref<4xf32>, i1) -> ()
  return
}
