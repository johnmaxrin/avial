// REQUIRES: tier0
// DHIR-CATEGORY: gpu-kernels
// These host views move or reinterpret the source pointer. One GPU can
// stage them directly. Without proof that the views stay inside their
// operands they cannot authorize communication into peer descriptors.
// RUN: %dhir_opt %s %config_1_gpu --linalg-to-dhir --std-to-dhir --dhir-to-mpi | FileCheck %s
// RUN: not %dhir_opt %s %config_2_gpu --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=PEER
// PEER: cannot establish safe delivery of output 0 across possibly aliased descriptors

// A view may run backwards, and its strides may be known only at run time: the
// memory it covers starts at the lowest element.
// CHECK-LABEL: func.func @backwards(
// CHECK:         gpu.launch_func
// CHECK:         %[[FIRST:.*]] = llvm.inttoptr
// CHECK:         arith.minsi
// CHECK:         arith.maxsi
// CHECK:         arith.mului_extended
// CHECK:         cf.assert {{.*}}, "invalid GPU host byte span"
// CHECK:         %[[LOWEST:.*]] = llvm.getelementptr %[[FIRST]]
// CHECK:         call @dhir_gpu_host_access(%[[LOWEST]], %{{.*}}, %c1_i32
// CHECK-NEXT:    memref.load
func.func @backwards(%a: memref<8xf32>, %o: memref<8xf32>, %stride: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%a : memref<8xf32>)
  %back = memref.reinterpret_cast %a to offset: [7], sizes: [8], strides: [%stride] : memref<8xf32> to memref<8xf32, strided<[?], offset: 7>>
  %y = memref.load %back[%c1] : memref<8xf32, strided<[?], offset: 7>>
  memref.store %y, %o[%c0] : memref<8xf32>
  return
}

// A memref.view moves the pointer, which its type does not say. So the kernel
// gets the address that is as far into the device's buffer as the view is into
// the host's. The same goes for an offset that is only known at run time.
// CHECK-LABEL: func.func @moved_views(
// CHECK:         %[[RAW:.*]] = memref.alloc() : memref<512xi8>
// CHECK:         %[[VIEW:.*]] = memref.view %[[RAW]]
// CHECK:         func.call @dhir_gpu_task_done()
// CHECK:         call @dhir_gpu_copies_on_device(
// CHECK:         scf.if
// CHECK:           %[[DEVICE:.*]] = func.call @dhir_gpu_acquire(%c0_i32
// CHECK:           memref.extract_aligned_pointer_as_index %[[VIEW]]
// CHECK:           %[[VIEWAT:.*]] = llvm.ptrtoint
// CHECK:           memref.extract_aligned_pointer_as_index %[[RAW]]
// CHECK:           %[[RAWAT:.*]] = llvm.ptrtoint
// CHECK:           %[[DISTANCE:.*]] = arith.subi %[[VIEWAT]], %[[RAWAT]]
// CHECK:           llvm.getelementptr %[[DEVICE]][%[[DISTANCE]]] : (!llvm.ptr, i64) -> !llvm.ptr, i8
// CHECK:           memref.reinterpret_cast {{.*}} to offset: [0], sizes: [1, 8, 8], strides: [64, 8, 1]
// CHECK:           func.call @dhir_gpu_acquire(%c1_i32
// CHECK:           llvm.getelementptr
// CHECK:           memref.reinterpret_cast {{.*}} to offset: [0], sizes: [1, 8, 8], strides: [80, 10, 1]
// CHECK:           gpu.launch_func
func.func @moved_views(%a: memref<1x8x8xf32>, %out: memref<4x8x10xf32>, %i: index) {
  %c256 = arith.constant 256 : index
  %raw = memref.alloc() : memref<512xi8>
  %v = memref.view %raw[%c256][] : memref<512xi8> to memref<1x8x8xf32>
  linalg.add ins(%a, %a : memref<1x8x8xf32>, memref<1x8x8xf32>) outs(%v : memref<1x8x8xf32>)
  %inside = memref.subview %out[%i, 0, 1] [1, 8, 8] [1, 1, 1]
    : memref<4x8x10xf32> to memref<1x8x8xf32, strided<[80, 10, 1], offset: ?>>
  memref.copy %v, %inside : memref<1x8x8xf32> to memref<1x8x8xf32, strided<[80, 10, 1], offset: ?>>
  memref.dealloc %raw : memref<512xi8>
  return
}

// A reinterpretation can address data outside the source descriptor's
// logical span. Do not offset a GPU allocation sized for the small view.
// CHECK-LABEL: func.func @wider_view(
// CHECK: gpu.launch_func
// CHECK-NOT: call @dhir_gpu_copies_on_device
// CHECK: memref.copy
func.func @wider_view(%a: memref<8xf32>, %first: memref<1xf32>) {
  %tmp = memref.alloc() : memref<8xf32>
  linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%tmp : memref<8xf32>)
  %evens = memref.reinterpret_cast %first to offset: [0], sizes: [8], strides: [2] : memref<1xf32> to memref<8xf32, strided<[2]>>
  memref.copy %tmp, %evens : memref<8xf32> to memref<8xf32, strided<[2]>>
  memref.dealloc %tmp : memref<8xf32>
  return
}

// A stack slot expires at the end of its allocation scope. Synchronize
// before the next iteration can reuse its address.
// CHECK-LABEL: func.func @stack_slot(
// CHECK: scf.for
// CHECK: memref.alloca()
// CHECK: gpu.launch_func
// CHECK: call @dhir_gpu_sync_host()
// CHECK-NEXT: }
// CHECK-NEXT: call @dhir_gpu_sync_host()
func.func @stack_slot(%a: memref<8xf32>, %out: memref<8xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  scf.for %i = %c0 to %c3 step %c1 {
    %slot = memref.alloca() : memref<8xf32>
    linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%slot : memref<8xf32>)
    linalg.mul ins(%slot, %a : memref<8xf32>, memref<8xf32>) outs(%out : memref<8xf32>)
  }
  return
}
