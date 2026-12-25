// REQUIRES: tier0
// DHIR-CATEGORY: gpu-kernels
// Data stays on the GPU between tasks, so dhir-to-mpi tells the runtime library
// what the host is about to do with a buffer: 1 reads, 2 writes, 6 overwrites
// all of it, and 32 more for a buffer the function allocates.
// RUN: %dhir_opt %s %config_1_gpu --linalg-to-dhir --std-to-dhir --dhir-to-mpi | FileCheck %s
// RUN: %dhir_opt %s %config_2_gpu --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=TWO
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=CPU
// RUN: %dhir_opt %s %config_3_hetero --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=HETERO

// A cluster without GPUs needs none of it. Neither does a program whose tasks
// all run on the CPU nodes of a cluster with GPUs, such as small ops on the
// first node: it does not have to be linked with the library.
// CPU-NOT: dhir_gpu
// RUN: split-file %S/Inputs/gpu_unused_node.txt %t
// RUN: %dhir_opt %t/small.mlir %t/cpu_node_first.json --linalg-to-dhir --std-to-dhir --dhir-to-mpi | FileCheck %t/small.mlir

#id = affine_map<(i) -> (i)>

// CHECK-LABEL: func.func @host_ops(
// CHECK-SAME:    %[[A:[^:]*]]: memref<8xf32>, %[[O:[^:]*]]: memref<8xf32>
func.func @host_ops(%a: memref<8xf32>, %o: memref<8xf32>, %x: f32, %i: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c7 = arith.constant 7 : index
  %c8 = arith.constant 8 : index
  %t = memref.alloc() : memref<8xf32>
  // A loop that writes every element.
  // CHECK:       %[[T:.*]] = memref.alloc()
  // CHECK:       extract_aligned_pointer_as_index %[[T]]
  // CHECK:       call @dhir_gpu_host_access({{.*}}, %c38_i32
  // CHECK-NEXT:  scf.for
  scf.for %k = %c0 to %c8 step %c1 {
    memref.store %x, %t[%k] : memref<8xf32>
  }
  // CHECK:       gpu.launch_func
  // CHECK-NEXT:  func.call @dhir_gpu_task_done()
  linalg.add ins(%a, %t : memref<8xf32>, memref<8xf32>) outs(%t : memref<8xf32>)
  // One that does not.
  // CHECK:       extract_aligned_pointer_as_index %[[T]]
  // CHECK:       call @dhir_gpu_host_access({{.*}}, %c34_i32
  // CHECK-NEXT:  scf.for
  scf.for %k = %c0 to %c7 step %c1 {
    memref.store %x, %t[%k] : memref<8xf32>
  }
  // CHECK:       gpu.launch_func
  linalg.add ins(%a, %t : memref<8xf32>, memref<8xf32>) outs(%t : memref<8xf32>)
  // CHECK:       extract_aligned_pointer_as_index %[[T]]
  // CHECK:       call @dhir_gpu_host_access({{.*}}, %c1_i32
  // CHECK-NEXT:  %[[X:.*]] = memref.load %[[T]]
  %y = memref.load %t[%i] : memref<8xf32>
  // The contents of a buffer that is freed are not copied back.
  // CHECK:       extract_aligned_pointer_as_index %[[T]]
  // CHECK:       call @dhir_gpu_discard(
  // CHECK-NEXT:  memref.dealloc %[[T]]
  memref.dealloc %t : memref<8xf32>
  // The caller may have pinned %o.
  // CHECK:       extract_aligned_pointer_as_index %[[O]]
  // CHECK:       call @dhir_gpu_host_access({{.*}}, %c2_i32
  // CHECK-NEXT:  memref.store %[[X]], %[[O]]
  memref.store %y, %o[%i] : memref<8xf32>
  // The caller may read and change its buffers after the call.
  // CHECK:       call @dhir_gpu_sync_host()
  // CHECK-NEXT:  mpi.barrier
  return
}

// An op that may use any memory.
func.func private @anything()
// CHECK-LABEL: func.func @unknown(
// CHECK:         gpu.launch_func
// CHECK:         call @dhir_gpu_sync_host()
// CHECK-NEXT:    call @anything()
// CHECK:         gpu.launch_func
func.func @unknown(%a: memref<8xf32>) {
  linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%a : memref<8xf32>)
  func.call @anything() : () -> ()
  linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%a : memref<8xf32>)
  return
}

// Whole buffers are copied by the runtime library, on the device if the source
// is newer there. To the inside of a padded buffer, a GPU task copies then.
// CHECK-LABEL: func.func @copies(
// CHECK-SAME:    %[[A:[^:]*]]: memref<8xf32>, %[[B:[^:]*]]: memref<8xf32>, %[[P:[^:]*]]: memref<10xf32>
// CHECK:         gpu.launch_func
// The buffer the target is part of (here all of it), the target, the source.
// CHECK:         %[[BINDEX:.*]] = memref.extract_aligned_pointer_as_index %[[B]]
// CHECK:         %[[BINT:.*]] = arith.index_cast %[[BINDEX]]
// CHECK:         %[[BPTR:.*]] = llvm.inttoptr %[[BINT]]
// CHECK:         %[[BINDEX2:.*]] = memref.extract_aligned_pointer_as_index %[[B]]
// CHECK:         %[[BINT2:.*]] = arith.index_cast %[[BINDEX2]]
// CHECK:         %[[BPTR2:.*]] = llvm.inttoptr %[[BINT2]]
// CHECK:         %[[AINDEX:.*]] = memref.extract_aligned_pointer_as_index %[[A]]
// CHECK:         %[[AINT:.*]] = arith.index_cast %[[AINDEX]]
// CHECK:         %[[APTR:.*]] = llvm.inttoptr %[[AINT]]
// CHECK:         call @dhir_gpu_copy(%[[BPTR]], %{{.*}}, %[[BPTR2]], %[[APTR]], %{{.*}})
// CHECK-NOT:     memref.copy
// CHECK:         %[[ON:.*]] = call @dhir_gpu_copies_on_device(
// CHECK:         %[[COND:.*]] = arith.cmpi ne, %[[ON]]
// CHECK:         scf.if %[[COND]] {
// CHECK:           memref.extract_aligned_pointer_as_index %[[A]]
// CHECK:           func.call @dhir_gpu_task_uses({{.*}}, %c1_i32
// CHECK:           memref.extract_aligned_pointer_as_index %[[P]]
// CHECK:           func.call @dhir_gpu_task_uses({{.*}}, %c3_i32
// The kernel gets a pointer to the first element.
// CHECK:           %[[FRONT:.*]] = memref.reinterpret_cast {{.*}} to offset: [0], sizes: [4], strides: [2]
// CHECK:           gpu.launch_func {{.*}}%[[FRONT]] :
// CHECK-NEXT:      func.call @dhir_gpu_task_done()
// CHECK-NEXT:    } else {
// CHECK:           func.call @dhir_gpu_host_access({{.*}}, %c1_i32
// CHECK:           func.call @dhir_gpu_host_access({{.*}}, %c2_i32
// CHECK-NEXT:      memref.copy
// CHECK-NEXT:    }
func.func @copies(%a: memref<8xf32>, %b: memref<8xf32>, %padded: memref<10xf32>) {
  linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%a : memref<8xf32>)
  memref.copy %a, %b : memref<8xf32> to memref<8xf32>
  %inside = memref.subview %padded[1] [8] [1] : memref<10xf32> to memref<8xf32, strided<[1], offset: 1>>
  %every_other = memref.subview %a[0] [4] [2] : memref<8xf32> to memref<4xf32, strided<[2]>>
  %front = memref.subview %inside[0] [4] [2] : memref<8xf32, strided<[1], offset: 1>> to memref<4xf32, strided<[2], offset: 1>>
  memref.copy %every_other, %front : memref<4xf32, strided<[2]>> to memref<4xf32, strided<[2], offset: 1>>
  return
}

// In a task loop, every iteration tells the runtime library again.
// CHECK-LABEL: func.func @loop(
// CHECK:         scf.for
// CHECK:           func.call @dhir_gpu_host_access({{.*}}, %c2_i32
// CHECK-NEXT:      memref.store
// CHECK:           gpu.launch_func
// CHECK:           func.call @dhir_gpu_host_access({{.*}}, %c1_i32
// CHECK-NEXT:      memref.load
func.func @loop(%a: memref<8xf32>, %seen: memref<8xf32>, %x: f32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  scf.for %k = %c0 to %c8 step %c1 {
    memref.store %x, %a[%k] : memref<8xf32>
    linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%a : memref<8xf32>)
    %y = memref.load %a[%k] : memref<8xf32>
    memref.store %y, %seen[%k] : memref<8xf32>
  }
  return
}

// Only a loop nest that surely writes every element overwrites the buffer (6);
// after any other (2), what the device has of it is still needed.
// CHECK-LABEL: func.func @partial_writes(
// In another order of the dimensions.
// CHECK:         call @dhir_gpu_host_access({{.*}}, %c6_i32{{[_0-9]*}})
// CHECK-NEXT:    scf.for
// Under a condition.
// CHECK:         call @dhir_gpu_host_access({{.*}}, %c2_i32{{[_0-9]*}})
// CHECK-NEXT:    scf.for
// Every second row.
// CHECK:         call @dhir_gpu_host_access({{.*}}, %c2_i32{{[_0-9]*}})
// CHECK-NEXT:    scf.for
// All rows but the first.
// CHECK:         call @dhir_gpu_host_access({{.*}}, %c2_i32{{[_0-9]*}})
// CHECK-NEXT:    scf.for
// The diagonal.
// CHECK:         call @dhir_gpu_host_access({{.*}}, %c2_i32{{[_0-9]*}})
// CHECK-NEXT:    scf.for
// In a loop without iterations.
// CHECK:         call @dhir_gpu_host_access({{.*}}, %c2_i32{{[_0-9]*}})
// CHECK-NEXT:    scf.for
// As many rows as the caller says.
// CHECK:         call @dhir_gpu_host_access({{.*}}, %c2_i32{{[_0-9]*}})
// CHECK-NEXT:    scf.for
func.func @partial_writes(%a: memref<4x4xf32>, %x: f32, %cond: i1, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  linalg.add ins(%a, %a : memref<4x4xf32>, memref<4x4xf32>) outs(%a : memref<4x4xf32>)
  scf.for %i = %c0 to %c4 step %c1 {
    scf.for %j = %c0 to %c4 step %c1 {
      memref.store %x, %a[%j, %i] : memref<4x4xf32>
    }
  }
  scf.for %i = %c0 to %c4 step %c1 {
    scf.for %j = %c0 to %c4 step %c1 {
      scf.if %cond {
        memref.store %x, %a[%i, %j] : memref<4x4xf32>
      }
    }
  }
  scf.for %i = %c0 to %c4 step %c2 {
    scf.for %j = %c0 to %c4 step %c1 {
      memref.store %x, %a[%i, %j] : memref<4x4xf32>
    }
  }
  scf.for %i = %c1 to %c4 step %c1 {
    scf.for %j = %c0 to %c4 step %c1 {
      memref.store %x, %a[%i, %j] : memref<4x4xf32>
    }
  }
  scf.for %i = %c0 to %c4 step %c1 {
    memref.store %x, %a[%i, %i] : memref<4x4xf32>
  }
  scf.for %k = %c0 to %c0 step %c1 {
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        memref.store %x, %a[%i, %j] : memref<4x4xf32>
      }
    }
  }
  scf.for %i = %c0 to %n step %c1 {
    scf.for %j = %c0 to %c4 step %c1 {
      memref.store %x, %a[%i, %j] : memref<4x4xf32>
    }
  }
  return
}

// The task's result for a buffer with gaps comes back in a temporary (22:
// overwrites a temporary). The host copies it into the buffer, so a device copy
// of that is old then.
// CHECK-LABEL: func.func @gaps_out(
// CHECK-SAME:    %[[A:[^:]*]]: memref<4x8xf32>
// CHECK:         %[[TMP:.*]] = memref.alloc() : memref<4x3xf32>
// CHECK:         func.call @dhir_gpu_task_uses({{.*}}, %c22_i32
// CHECK:         gpu.launch_func
// CHECK-NEXT:    func.call @dhir_gpu_task_done()
// CHECK:         func.call @dhir_gpu_host_access({{.*}}, %c2_i32
// CHECK-NEXT:    memref.copy %[[TMP]]
// CHECK-NEXT:    memref.dealloc %[[TMP]]
func.func @gaps_out(%a: memref<4x8xf32>, %b: memref<4x3xf32>) {
  %cols = memref.subview %a[0, 0] [4, 3] [1, 1] : memref<4x8xf32> to memref<4x3xf32, strided<[8, 1]>>
  linalg.add ins(%b, %b : memref<4x3xf32>, memref<4x3xf32>) outs(%cols : memref<4x3xf32, strided<[8, 1]>>)
  return
}

// Only memory that is surely constant may stay on the device between calls (9):
// a global that may change may not, nor a buffer that is perhaps not a global.
memref.global "private" constant @table : memref<8xf32> = dense<2.0>
memref.global "private" @state : memref<8xf32> = dense<1.0>
// CHECK-LABEL: func.func @globals(
// CHECK:         func.call @dhir_gpu_task_uses({{.*}}, %c6_i32
// CHECK:         func.call @dhir_gpu_task_uses({{.*}}, %c9_i32
// CHECK:         func.call @dhir_gpu_task_uses({{.*}}, %c1_i32
// CHECK:         gpu.launch_func
// CHECK:         func.call @dhir_gpu_task_uses({{.*}}, %c6_i32
// CHECK:         func.call @dhir_gpu_task_uses({{.*}}, %c1_i32
// CHECK:         func.call @dhir_gpu_task_uses({{.*}}, %c9_i32
// CHECK:         gpu.launch_func
func.func @globals(%a: memref<8xf32>, %o: memref<8xf32>, %p: memref<8xf32>, %cond: i1) {
  %table = memref.get_global @table : memref<8xf32>
  %state = memref.get_global @state : memref<8xf32>
  %either = arith.select %cond, %table, %a : memref<8xf32>
  linalg.add ins(%table, %state : memref<8xf32>, memref<8xf32>) outs(%o : memref<8xf32>)
  linalg.add ins(%either, %table : memref<8xf32>, memref<8xf32>) outs(%p : memref<8xf32>)
  return
}

// Ops after a task loop, where there are no more tasks.
// CHECK-LABEL: func.func @after_loop(
// CHECK:         scf.for
// CHECK:           gpu.launch_func
// CHECK:         call @dhir_gpu_host_access({{.*}}, %c1_i32
// CHECK-NEXT:    memref.load
// CHECK:         call @dhir_gpu_host_access({{.*}}, %c2_i32
// CHECK-NEXT:    memref.store
func.func @after_loop(%a: memref<8xf32>, %o: memref<8xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  scf.for %k = %c0 to %c8 step %c1 {
    linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%a : memref<8xf32>)
  }
  %y = memref.load %a[%c1] : memref<8xf32>
  memref.store %y, %o[%c0] : memref<8xf32>
  return
}

// A view may run backwards, and its strides may be known only at run time: the
// memory it covers starts at the lowest element.
// CHECK-LABEL: func.func @backwards(
// CHECK:         gpu.launch_func
// CHECK:         %[[FIRST:.*]] = llvm.inttoptr
// CHECK:         arith.minsi
// CHECK:         arith.maxsi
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

// Before the nodes exchange what they wrote, each hears whose region it is.
// TWO-LABEL: func.func @loop(
// TWO:         func.call @dhir_gpu_before_exchange({{.*}}, %c0_i32{{[_0-9]*}}, %{{.*}}, %c1_i32{{[_0-9]*}})
// TWO:         func.call @dhir_gpu_before_exchange({{.*}}, %c1_i32{{[_0-9]*}}, %{{.*}}, %c1_i32{{[_0-9]*}})
// TWO:         func.call @dhir_comm_allgather(

// A CPU node's task tells what it reads first: the caller may pass one buffer
// for %a and %o, and what the device has newer of it must come back before the
// task's output makes it old.
// HETERO-LABEL: func.func @cpu_task(
// HETERO-COUNT-2: call @dhir_gpu_task_uses(
// HETERO:         gpu.launch_func
// HETERO:         scf.if
// HETERO-NOT:     @dhir_gpu_host_access({{.*}}, %c6_i32
// HETERO:         func.call @dhir_gpu_host_access({{.*}}, %c1_i32
// HETERO:         func.call @dhir_gpu_host_access({{.*}}, %c6_i32
// HETERO:         scf.if
func.func @cpu_task(%a: memref<9x8xf32>, %o: memref<9x8xf32>) {
  linalg.exp ins(%a : memref<9x8xf32>) outs(%o : memref<9x8xf32>)
  return
}

// A fill of a buffer that the device uses next is a call of the runtime
// library, which does it on the device or leaves it to the loops: of the whole
// buffer (128 bytes), or of the part that the loops write (64 of them). Loops
// that also store something else stay as they are.
// CHECK-LABEL: func.func @fills(
// CHECK:         %[[WHOLE:.*]] = arith.constant 128 : index
// CHECK:         %[[ALL:.*]] = arith.constant 128 : index
// CHECK-NEXT:    %[[ALLBYTES:.*]] = arith.index_cast %[[ALL]]
// CHECK-NEXT:    %[[DONE:.*]] = call @dhir_gpu_fill(%{{.*}}, %{{.*}}, %{{.*}}, %[[ALLBYTES]], %{{.*}})
// CHECK:         %[[TODO:.*]] = arith.cmpi eq, %[[DONE]]
// CHECK-NEXT:    scf.if %[[TODO]] {
// CHECK:           func.call @dhir_gpu_host_access(
// CHECK-NEXT:      scf.for
// CHECK:             memref.store
// CHECK:         gpu.launch_func
// CHECK:         arith.constant 128 : index
// CHECK:         %[[SOME:.*]] = arith.constant 64 : index
// CHECK-NEXT:    %[[SOMEBYTES:.*]] = arith.index_cast %[[SOME]]
// CHECK-NEXT:    call @dhir_gpu_fill(%{{.*}}, %{{.*}}, %{{.*}}, %[[SOMEBYTES]], %{{.*}})
// CHECK:         gpu.launch_func
// CHECK-NOT:     @dhir_gpu_fill(
// CHECK:         call @dhir_gpu_host_access(
// CHECK:         call @dhir_gpu_host_access(
// CHECK-NEXT:    scf.for
// CHECK-NEXT:      scf.for
// CHECK-NEXT:        memref.store
// CHECK-NEXT:        memref.store
// CHECK:         gpu.launch_func
func.func @fills(%a: memref<4x8xf32>, %x: f32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %t = memref.alloc() : memref<4x8xf32>
  %u = memref.alloc() : memref<4x8xf32>
  scf.for %i = %c0 to %c4 step %c1 {
    scf.for %j = %c0 to %c8 step %c1 {
      memref.store %x, %t[%i, %j] : memref<4x8xf32>
    }
  }
  linalg.add ins(%a, %t : memref<4x8xf32>, memref<4x8xf32>) outs(%t : memref<4x8xf32>)
  %rows = memref.subview %t[1, 0] [2, 8] [1, 1] : memref<4x8xf32> to memref<2x8xf32, strided<[8, 1], offset: 8>>
  scf.for %i = %c0 to %c2 step %c1 {
    scf.for %j = %c0 to %c8 step %c1 {
      memref.store %x, %rows[%i, %j] : memref<2x8xf32, strided<[8, 1], offset: 8>>
    }
  }
  linalg.add ins(%a, %t : memref<4x8xf32>, memref<4x8xf32>) outs(%t : memref<4x8xf32>)
  scf.for %i = %c0 to %c4 step %c1 {
    scf.for %j = %c0 to %c8 step %c1 {
      memref.store %x, %t[%i, %j] : memref<4x8xf32>
      memref.store %x, %u[%i, %j] : memref<4x8xf32>
    }
  }
  linalg.add ins(%u, %t : memref<4x8xf32>, memref<4x8xf32>) outs(%a : memref<4x8xf32>)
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

// On two nodes, each copies only its rows into the padded buffer, and the kernel
// gets the memory from the first to the last of them.
// TWO-LABEL: func.func @own_rows(
// TWO:         %[[PAD:.*]] = memref.alloc() : memref<6x10xf32>
// TWO:         %[[INSIDE:.*]] = memref.subview %[[PAD]][0, 1] [6, 8] [1, 1]
// TWO:         arith.cmpi eq, %{{.*}}, %c0_i32
// TWO-NEXT:    scf.if
// TWO-NEXT:      memref.subview %{{.*}}[0, 0] [3, 8] [1, 1]
// TWO-NEXT:      memref.subview %[[INSIDE]][0, 0] [3, 8] [1, 1]
// TWO:         arith.cmpi eq, %{{.*}}, %c1_i32
// TWO-NEXT:    scf.if
// TWO-NEXT:      %[[FROM:.*]] = memref.subview %{{.*}}[3, 0] [3, 8] [1, 1]
// TWO-NEXT:      %[[TO:.*]] = memref.subview %[[INSIDE]][3, 0] [3, 8] [1, 1]
// TWO:           func.call @dhir_gpu_copies_on_device(
// TWO:             func.call @dhir_gpu_acquire(%c0_i32
// TWO-NOT:         llvm.getelementptr
// TWO:             memref.reinterpret_cast {{.*}} to offset: [0], sizes: [3, 8], strides: [8, 1]
// TWO:             func.call @dhir_gpu_acquire(%c1_i32
// TWO-NOT:         llvm.getelementptr
// TWO:             memref.reinterpret_cast {{.*}} to offset: [0], sizes: [3, 8], strides: [10, 1]
// TWO:             gpu.launch_func
// TWO:           } else {
// TWO:             memref.copy %[[FROM]], %[[TO]]
func.func @own_rows(%a: memref<6x8xf32>, %o: memref<6x10xf32>) {
  %t = memref.alloc() : memref<6x8xf32>
  linalg.add ins(%a, %a : memref<6x8xf32>, memref<6x8xf32>) outs(%t : memref<6x8xf32>)
  %pad = memref.alloc() : memref<6x10xf32>
  %inside = memref.subview %pad[0, 1] [6, 8] [1, 1] : memref<6x10xf32> to memref<6x8xf32, strided<[10, 1], offset: 1>>
  memref.copy %t, %inside : memref<6x8xf32> to memref<6x8xf32, strided<[10, 1], offset: 1>>
  linalg.add ins(%pad, %pad : memref<6x10xf32>, memref<6x10xf32>) outs(%o : memref<6x10xf32>)
  return
}
