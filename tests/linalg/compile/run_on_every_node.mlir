// REQUIRES: tier0
// DHIR-CATEGORY: linalg-partitioning (which ops may run on every node)
// Running a small op on every node saves the message for its result, which every node loads here. It is right only if
// all it uses is the same on every node.
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --linalg-to-dhir | FileCheck %s
// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --distribute-min-work=0 | FileCheck %s --check-prefix=FREE
// Without GPUs, that holds for a large op as well; with GPUs, their tasks are faster than every node's CPU.
// RUN: %dhir_opt %s %config_2_gpu --linalg-to-dhir | FileCheck %s --check-prefix=GPU
// RUN: %dhir_opt %s %config_2_mixed --linalg-to-dhir | FileCheck %s --check-prefix=GPU

// Integer arguments and defined constant globals are available to replicated
// initializers without delivery.
memref.global "private" constant @weight : memref<1xf32> = dense<0.5>
// CHECK-LABEL: func.func @same_scalars(
// CHECK-NOT:     "dhir.task"
// CHECK:         return
// GPU-LABEL:   func.func @same_scalars(
// GPU-NOT:       "dhir.task"
// GPU:           return
func.func @same_scalars(%s: i32, %first: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  %w = memref.get_global @weight : memref<1xf32>
  %half = memref.load %w[%c0] : memref<1xf32>
  %v = arith.sitofp %s : i32 to f32
  %scaled = arith.mulf %v, %half : f32
  %t = memref.alloc() : memref<8xf32>
  linalg.fill ins(%scaled : f32) outs(%t : memref<8xf32>)
  linalg.add ins(%t, %t : memref<8xf32>, memref<8xf32>) outs(%t : memref<8xf32>)
  %x = memref.load %t[%c0] : memref<8xf32>
  memref.store %x, %first[%c0] : memref<1xf32>
  memref.dealloc %t : memref<8xf32>
  return
}

// A floating argument can be published directly to tasks. That does not
// change an expression computed before the tasks or justify replicating it.
// CHECK-LABEL: func.func @computed_before_tasks(
// CHECK:         arith.mulf
// CHECK:         name = "unpartitioned",{{.*}} partitioned = false
// CHECK:         needBroadcast = false
// GPU-LABEL:   func.func @computed_before_tasks(
// GPU:           name = "unpartitioned",{{.*}} partitioned = false
func.func @computed_before_tasks(%s: f32, %first: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  %half = arith.constant 0.5 : f32
  %scaled = arith.mulf %s, %half : f32
  %t = memref.alloc() : memref<8xf32>
  %u = memref.alloc() : memref<8xf32>
  linalg.fill ins(%scaled : f32) outs(%t : memref<8xf32>)
  linalg.add ins(%t, %t : memref<8xf32>, memref<8xf32>) outs(%t : memref<8xf32>)
  %x = memref.load %t[%c0] : memref<8xf32>
  linalg.fill ins(%x : f32) outs(%u : memref<8xf32>)
  linalg.add ins(%u, %u : memref<8xf32>, memref<8xf32>) outs(%u : memref<8xf32>)
  %y = memref.load %u[%c0] : memref<8xf32>
  memref.store %y, %first[%c0] : memref<1xf32>
  memref.dealloc %t : memref<8xf32>
  memref.dealloc %u : memref<8xf32>
  return
}

// CHECK-LABEL: func.func @large(
// CHECK-NOT:     "dhir.task"
// CHECK:         return
// GPU-LABEL:   func.func @large(
// GPU-COUNT-2:   partitioned = true
// GPU:           return
func.func @large(%first: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  %one = arith.constant 1.0 : f32
  %t = memref.alloc() : memref<512x512xf32>
  linalg.fill ins(%one : f32) outs(%t : memref<512x512xf32>)
  linalg.add ins(%t, %t : memref<512x512xf32>, memref<512x512xf32>) outs(%t : memref<512x512xf32>)
  %y = memref.load %t[%c0, %c0] : memref<512x512xf32>
  memref.store %y, %first[%c0] : memref<1xf32>
  memref.dealloc %t : memref<512x512xf32>
  return
}

// Only node 0 is sure to have all of an argument.
// CHECK-LABEL: func.func @reads_argument(
// CHECK:         needBroadcast = false
// CHECK:         return
func.func @reads_argument(%a: memref<8xf32>, %first: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  %t = memref.alloc() : memref<8xf32>
  linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%t : memref<8xf32>)
  %y = memref.load %t[%c0] : memref<8xf32>
  memref.store %y, %first[%c0] : memref<1xf32>
  memref.dealloc %t : memref<8xf32>
  return
}

// CHECK-LABEL: func.func @reads_copy_of_argument(
// CHECK:         needBroadcast = false
// CHECK:         return
func.func @reads_copy_of_argument(%a: memref<8xf32>, %first: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  %t = memref.alloc() : memref<8xf32>
  memref.copy %a, %t : memref<8xf32> to memref<8xf32>
  linalg.add ins(%t, %t : memref<8xf32>, memref<8xf32>) outs(%t : memref<8xf32>)
  %y = memref.load %t[%c0] : memref<8xf32>
  memref.store %y, %first[%c0] : memref<1xf32>
  memref.dealloc %t : memref<8xf32>
  return
}

// Before, a scalar from an argument did not count, whether the op's body uses it, or a fill before the op.
// CHECK-LABEL: func.func @captures_loaded_scalar(
// CHECK:         needBroadcast = false
// CHECK:         return
#i = affine_map<(i) -> (i)>
func.func @captures_loaded_scalar(%a: memref<8xf32>, %first: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  %one = arith.constant 1.0 : f32
  %x = memref.load %a[%c0] : memref<8xf32>
  %t = memref.alloc() : memref<8xf32>
  linalg.fill ins(%one : f32) outs(%t : memref<8xf32>)
  linalg.generic {indexing_maps = [#i], iterator_types = ["parallel"]} outs(%t : memref<8xf32>) {
  ^bb0(%o: f32):
    %m = arith.mulf %o, %x : f32
    linalg.yield %m : f32
  }
  %y = memref.load %t[%c0] : memref<8xf32>
  memref.store %y, %first[%c0] : memref<1xf32>
  memref.dealloc %t : memref<8xf32>
  return
}

// CHECK-LABEL: func.func @filled_with_loaded_scalar(
// CHECK:         needBroadcast = false
// CHECK:         return
func.func @filled_with_loaded_scalar(%a: memref<8xf32>, %first: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  %x = memref.load %a[%c0] : memref<8xf32>
  %t = memref.alloc() : memref<8xf32>
  linalg.fill ins(%x : f32) outs(%t : memref<8xf32>)
  linalg.add ins(%t, %t : memref<8xf32>, memref<8xf32>) outs(%t : memref<8xf32>)
  %y = memref.load %t[%c0] : memref<8xf32>
  memref.store %y, %first[%c0] : memref<1xf32>
  memref.dealloc %t : memref<8xf32>
  return
}

// What a store writes is not traced, nor what a call returns.
// CHECK-LABEL: func.func @stored_into(
// CHECK:         needBroadcast = false
// CHECK:         return
func.func @stored_into(%s: f32, %first: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  %one = arith.constant 1.0 : f32
  %t = memref.alloc() : memref<8xf32>
  linalg.fill ins(%one : f32) outs(%t : memref<8xf32>)
  memref.store %s, %t[%c0] : memref<8xf32>
  linalg.add ins(%t, %t : memref<8xf32>, memref<8xf32>) outs(%t : memref<8xf32>)
  %y = memref.load %t[%c0] : memref<8xf32>
  memref.store %y, %first[%c0] : memref<1xf32>
  memref.dealloc %t : memref<8xf32>
  return
}

// CHECK-LABEL: func.func @from_call(
// CHECK:         needBroadcast = false
// CHECK:         return
func.func private @rank() -> f32
func.func @from_call(%first: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  %x = func.call @rank() : () -> f32
  %t = memref.alloc() : memref<8xf32>
  linalg.fill ins(%x : f32) outs(%t : memref<8xf32>)
  linalg.add ins(%t, %t : memref<8xf32>, memref<8xf32>) outs(%t : memref<8xf32>)
  %y = memref.load %t[%c0] : memref<8xf32>
  memref.store %y, %first[%c0] : memref<1xf32>
  memref.dealloc %t : memref<8xf32>
  return
}

// The loop carries a new value back to the next iteration.
// CHECK-LABEL: func.func @in_loop(
// CHECK:         scf.for
// CHECK:           "dhir.task"
// CHECK:         return
func.func @in_loop(%first: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %one = arith.constant 1.0 : f32
  %t = memref.alloc() : memref<8xf32>
  linalg.fill ins(%one : f32) outs(%t : memref<8xf32>)
  scf.for %i = %c0 to %c3 step %c1 {
    linalg.add ins(%t, %t : memref<8xf32>, memref<8xf32>) outs(%t : memref<8xf32>)
  }
  %y = memref.load %t[%c0] : memref<8xf32>
  memref.store %y, %first[%c0] : memref<1xf32>
  memref.dealloc %t : memref<8xf32>
  return
}

// The body reads a buffer that the op does not list.
// CHECK-LABEL: func.func @captures_buffer(
// CHECK:         "dhir.task"
// CHECK:         return
func.func @captures_buffer(%first: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  %one = arith.constant 1.0 : f32
  %t = memref.alloc() : memref<8xf32>
  %u = memref.alloc() : memref<8xf32>
  linalg.fill ins(%one : f32) outs(%t : memref<8xf32>)
  linalg.fill ins(%one : f32) outs(%u : memref<8xf32>)
  linalg.generic {indexing_maps = [#i], iterator_types = ["parallel"]} outs(%t : memref<8xf32>) {
  ^bb0(%o: f32):
    %x = memref.load %u[%c0] : memref<8xf32>
    %m = arith.mulf %o, %x : f32
    linalg.yield %m : f32
  }
  %y = memref.load %t[%c0] : memref<8xf32>
  memref.store %y, %first[%c0] : memref<1xf32>
  memref.dealloc %t : memref<8xf32>
  memref.dealloc %u : memref<8xf32>
  return
}

// The same two constant copies establish agreement only under common control.
memref.global "private" constant @left : memref<8xf32> = dense<2.0>
memref.global "private" constant @right : memref<8xf32> = dense<3.0>
// FREE-LABEL: func.func @divergent_copies(
// FREE: name = "unpartitioned", needBroadcast = false
// FREE-NOT: "dhir.task"
// FREE: return
// CHECK-LABEL: func.func @divergent_copies(
// CHECK: scf.if
// CHECK: "dhir.task"{{.*}}name = "unpartitioned"
// CHECK-SAME: needBroadcast = false
// CHECK: return
func.func @divergent_copies(%first: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  %a = memref.get_global @left : memref<8xf32>
  %b = memref.get_global @right : memref<8xf32>
  %t = memref.alloc() : memref<8xf32>
  %p = memref.extract_aligned_pointer_as_index %first : memref<1xf32> -> index
  %q = memref.extract_aligned_pointer_as_index %t : memref<8xf32> -> index
  %cond = arith.cmpi ult, %p, %q : index
  scf.if %cond {
    memref.copy %a, %t : memref<8xf32> to memref<8xf32>
  } else {
    memref.copy %b, %t : memref<8xf32> to memref<8xf32>
  }
  linalg.add ins(%t, %t : memref<8xf32>, memref<8xf32>) outs(%t : memref<8xf32>)
  %y = memref.load %t[%c0] : memref<8xf32>
  memref.store %y, %first[%c0] : memref<1xf32>
  memref.dealloc %t : memref<8xf32>
  return
}

// A late local write cannot retroactively change an earlier input. A
// uniform branch and a copy of the join both preserve current contents.
// FREE-LABEL: func.func @uniform_copies(
// FREE-COUNT-4: partitioned = true
// CHECK-LABEL: func.func @uniform_copies(
// CHECK: scf.if
// CHECK-NOT: "dhir.task"
// CHECK: memref.store %arg1
// CHECK: return
func.func @uniform_copies(%cond: i1, %later: f32, %first: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  %a = memref.get_global @left : memref<8xf32>
  %b = memref.get_global @right : memref<8xf32>
  %t = memref.alloc() : memref<8xf32>
  %u = memref.alloc() : memref<8xf32>
  scf.if %cond {
    memref.copy %a, %t : memref<8xf32> to memref<8xf32>
  } else {
    memref.copy %b, %t : memref<8xf32> to memref<8xf32>
  }
  memref.copy %t, %u : memref<8xf32> to memref<8xf32>
  linalg.add ins(%u, %u : memref<8xf32>, memref<8xf32>) outs(%u : memref<8xf32>)
  %y = memref.load %u[%c0] : memref<8xf32>
  memref.store %y, %first[%c0] : memref<1xf32>
  memref.store %later, %t[%c0] : memref<8xf32>
  memref.dealloc %u : memref<8xf32>
  memref.dealloc %t : memref<8xf32>
  return
}

// After a zero-trip loop the initial version is still root-only. The
// backedge cannot supply the first RMW or the reader after the bypass.
// FREE-LABEL: func.func @zero_trip_version(
// FREE: scf.for
// FREE: name = "unpartitioned"
// FREE: name = "unpartitioned"
// FREE-NOT: partitioned = true
// FREE: return
func.func @zero_trip_version(%input: memref<8xf32>, %n: index, %out: memref<8xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %t = memref.alloc() : memref<8xf32>
  memref.copy %input, %t : memref<8xf32> to memref<8xf32>
  scf.for %i = %c0 to %n step %c1 {
    linalg.add ins(%t, %t : memref<8xf32>, memref<8xf32>) outs(%t : memref<8xf32>)
  }
  linalg.add ins(%t, %t : memref<8xf32>, memref<8xf32>) outs(%out : memref<8xf32>)
  memref.dealloc %t : memref<8xf32>
  return
}
