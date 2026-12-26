// REQUIRES: tier0
// DHIR-CATEGORY: broadcast-analysis (which readers make a partitioned output need a broadcast)
// Hidden readers do not impose a completion-time publication contract.
// Schedule import recovers their actual demands, including loop backedges.
// tests/linalg/handwritten/bcast_missed_readers.mlir runs @loop_reader, @rows_in_loop, @select_reader, @with_call,
// @global_in_call and @pointer_reader end to end.
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --linalg-to-dhir --distribute-min-work=0 -o %t.tasks
// RUN: FileCheck %s --input-file=%t.tasks
// RUN: %dhir_opt %t.tasks %configs/system_config_4_cpu.json --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=ACTUAL

#id = affine_map<(d0) -> (d0)>
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>

func.func private @tick()

// On the next iteration the first op reads all of %buf in its body, where each node has computed only its own rows,
// so the second op's output is broadcast.
// ACTUAL-LABEL: func.func @loop_reader(
// ACTUAL: call @dhir_comm_allgather(
// ACTUAL: mpi.barrier
// CHECK-LABEL: func.func @loop_reader(
// CHECK:         localOutputs = array<i64: 0>,{{.*}} needBroadcast = false,{{.*}} partitioned = true
// CHECK:           }) {repId = 1 : i64}
// CHECK:         localOutputs = array<i64: 0>,{{.*}} needBroadcast = false,{{.*}} partitioned = true
// CHECK:           }) {repId = 1 : i64}
// CHECK:         localOutputs = array<i64: 0>,{{.*}} needBroadcast = false,{{.*}} partitioned = true
// CHECK:           }) {repId = 1 : i64}
// CHECK:         localOutputs = array<i64: 0>,{{.*}} needBroadcast = false,{{.*}} partitioned = true
// CHECK:           }) {repId = 1 : i64}
// CHECK:         localOutputs = array<i64: 0>,{{.*}} needBroadcast = false,{{.*}} partitioned = true
// CHECK:           }) {repId = 2 : i64}
// CHECK:         localOutputs = array<i64: 0>,{{.*}} needBroadcast = false,{{.*}} partitioned = true
// CHECK:           }) {repId = 2 : i64}
// CHECK:         localOutputs = array<i64: 0>,{{.*}} needBroadcast = false,{{.*}} partitioned = true
// CHECK:           }) {repId = 2 : i64}
// CHECK:         localOutputs = array<i64: 0>,{{.*}} needBroadcast = false,{{.*}} partitioned = true
// CHECK:           }) {repId = 2 : i64}
func.func @loop_reader(%buf: memref<16xf32>, %out: memref<16xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %c15 = arith.constant 15 : index
  scf.for %t = %c0 to %c3 step %c1 {
    linalg.generic {indexing_maps = [#id], iterator_types = ["parallel"]}
        outs(%out : memref<16xf32>) {
    ^bb0(%o: f32):
      %i = linalg.index 0 : index
      %j = arith.subi %c15, %i : index
      %v = memref.load %buf[%j] : memref<16xf32>
      linalg.yield %v : f32
    }
    linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
        ins(%out : memref<16xf32>) outs(%buf : memref<16xf32>) {
    ^bb0(%a: f32, %b: f32):
      %w = arith.addf %a, %a : f32
      linalg.yield %w : f32
    }
  }
  return
}

// The same, but the first op's body reads another buffer.
// ACTUAL-LABEL: func.func @loop_other(
// ACTUAL-NOT: call @dhir_comm_allgather(
// ACTUAL: mpi.barrier
// CHECK-LABEL: func.func @loop_other(
// CHECK-COUNT-8: needBroadcast = false
// CHECK-NOT:     needBroadcast = true
func.func @loop_other(%buf: memref<16xf32>, %out: memref<16xf32>, %side: memref<16xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %c15 = arith.constant 15 : index
  scf.for %t = %c0 to %c3 step %c1 {
    linalg.generic {indexing_maps = [#id], iterator_types = ["parallel"]}
        outs(%out : memref<16xf32>) {
    ^bb0(%o: f32):
      %i = linalg.index 0 : index
      %j = arith.subi %c15, %i : index
      %v = memref.load %side[%j] : memref<16xf32>
      linalg.yield %v : f32
    }
    linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
        ins(%out : memref<16xf32>) outs(%buf : memref<16xf32>) {
    ^bb0(%a: f32, %b: f32):
      %w = arith.addf %a, %a : f32
      linalg.yield %w : f32
    }
  }
  return
}

// The first op reads %a, which the second writes, by the rows each node computes itself: no broadcast.
// ACTUAL-LABEL: func.func @rows_in_loop(
// ACTUAL-NOT: call @dhir_comm_allgather(
// ACTUAL: mpi.barrier
// CHECK-LABEL: func.func @rows_in_loop(
// CHECK-COUNT-8: needBroadcast = false
// CHECK-NOT:     needBroadcast = true
func.func @rows_in_loop(%a: memref<16x16xf32>, %b: memref<16x16xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  scf.for %i = %c0 to %c3 step %c1 {
    %t = memref.alloc() : memref<16x16xf32>
    linalg.mul ins(%a, %b : memref<16x16xf32>, memref<16x16xf32>) outs(%t : memref<16x16xf32>)
    linalg.add ins(%t, %b : memref<16x16xf32>, memref<16x16xf32>) outs(%a : memref<16x16xf32>)
    memref.dealloc %t : memref<16x16xf32>
  }
  return
}

// A load through a select that may pick %a.
// ACTUAL-LABEL: func.func @select_reader(
// ACTUAL: call @dhir_comm_allgather(
// ACTUAL: mpi.barrier
// CHECK-LABEL: func.func @select_reader(
// CHECK-COUNT-4: needBroadcast = false
func.func @select_reader(%x: memref<16xf32>, %a: memref<16xf32>, %other: memref<16xf32>,
                         %res: memref<1xf32>, %c: i1) {
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%a : memref<16xf32>)
  %s = arith.select %c, %a, %other : memref<16xf32>
  %v = memref.load %s[%c5] : memref<16xf32>
  memref.store %v, %res[%c0] : memref<1xf32>
  return
}

// A select of two other buffers.
// ACTUAL-LABEL: func.func @select_other(
// ACTUAL-NOT: call @dhir_comm_allgather(
// ACTUAL: mpi.barrier
// CHECK-LABEL: func.func @select_other(
// CHECK-COUNT-4: needBroadcast = false
// CHECK-NOT:     needBroadcast = true
func.func @select_other(%x: memref<16xf32>, %a: memref<16xf32>, %o1: memref<16xf32>, %o2: memref<16xf32>,
                        %res: memref<1xf32>, %c: i1) {
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%a : memref<16xf32>)
  %s = arith.select %c, %o1, %o2 : memref<16xf32>
  %v = memref.load %s[%c5] : memref<16xf32>
  memref.store %v, %res[%c0] : memref<1xf32>
  return
}

// A load in a loop that also calls a function, so that the loop's effects are unknown.
// ACTUAL-LABEL: func.func @with_call(
// ACTUAL: call @dhir_comm_allgather(
// ACTUAL: mpi.barrier
// CHECK-LABEL: func.func @with_call(
// CHECK-COUNT-4: needBroadcast = false
func.func @with_call(%x: memref<16xf32>, %a: memref<16xf32>, %res: memref<2xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c5 = arith.constant 5 : index
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%a : memref<16xf32>)
  scf.for %t = %c0 to %c2 step %c1 {
    func.call @tick() : () -> ()
    %v = memref.load %a[%c5] : memref<16xf32>
    memref.store %v, %res[%t] : memref<2xf32>
  }
  return
}

// The same loop, using only another buffer. The function called cannot know of %a, which is allocated here.
// ACTUAL-LABEL: func.func @call_other(
// ACTUAL-NOT: call @dhir_comm_allgather(
// ACTUAL: mpi.barrier
// CHECK-LABEL: func.func @call_other(
// CHECK-COUNT-8: needBroadcast = false
// CHECK-NOT:     needBroadcast = true
func.func @call_other(%x: memref<16xf32>, %out: memref<16xf32>, %b: memref<16xf32>, %res: memref<2xf32>) {
  %a = memref.alloc() : memref<16xf32>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c5 = arith.constant 5 : index
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%a : memref<16xf32>)
  scf.for %t = %c0 to %c2 step %c1 {
    func.call @tick() : () -> ()
    %v = memref.load %b[%c5] : memref<16xf32>
    memref.store %v, %res[%t] : memref<2xf32>
  }
  linalg.add ins(%a, %x : memref<16xf32>, memref<16xf32>) outs(%out : memref<16xf32>)
  memref.dealloc %a : memref<16xf32>
  return
}

// A hand-written task (as an earlier pass may leave) whose body, not its operands, reads %a.
// CHECK-LABEL: func.func @task_reader(
// CHECK-COUNT-4: needBroadcast = false
func.func @task_reader(%x: memref<16xf32>, %a: memref<16xf32>, %res: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%a : memref<16xf32>)
  %t = "dhir.task"(%res) <{operandSegmentSizes = array<i32: 0, 1, 0, 0>, partitioned = false, outRanges = array<i64: 0, 1>, target = #node0}> ({
    %v = memref.load %a[%c5] : memref<16xf32>
    memref.store %v, %res[%c0] : memref<1xf32>
    "dhir.yield"() : () -> ()
  }) : (memref<1xf32>) -> !dhir.taskref
  return
}

// The same task, reading another buffer.
// CHECK-LABEL: func.func @task_other(
// CHECK-COUNT-4: needBroadcast = false
// CHECK-NOT:     needBroadcast = true
func.func @task_other(%x: memref<16xf32>, %a: memref<16xf32>, %b: memref<16xf32>, %res: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%a : memref<16xf32>)
  %t = "dhir.task"(%res) <{operandSegmentSizes = array<i32: 0, 1, 0, 0>, partitioned = false, outRanges = array<i64: 0, 1>, target = #node0}> ({
    %v = memref.load %b[%c5] : memref<16xf32>
    memref.store %v, %res[%c0] : memref<1xf32>
    "dhir.yield"() : () -> ()
  }) : (memref<1xf32>) -> !dhir.taskref
  return
}

memref.global "private" @state : memref<16xf32> = uninitialized
func.func private @peek(memref<1xf32>)
func.func private @keep(memref<16xf32>)
func.func private @next() -> f32

// The function called may read the global, though the call does not name it.
// ACTUAL-LABEL: func.func @global_in_call(
// ACTUAL: call @dhir_comm_allgather(
// ACTUAL: mpi.barrier
// CHECK-LABEL: func.func @global_in_call(
// CHECK-COUNT-4: needBroadcast = false
func.func @global_in_call(%x: memref<16xf32>, %res: memref<1xf32>) {
  %g = memref.get_global @state : memref<16xf32>
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%g : memref<16xf32>)
  func.call @peek(%res) : (memref<1xf32>) -> ()
  return
}

// The caller may have made %a from memory that the function called knows.
// ACTUAL-LABEL: func.func @argument_in_call(
// ACTUAL: call @dhir_comm_allgather(
// ACTUAL: mpi.barrier
// CHECK-LABEL: func.func @argument_in_call(
// CHECK-COUNT-4: needBroadcast = false
func.func @argument_in_call(%x: memref<16xf32>, %a: memref<16xf32>, %res: memref<1xf32>) {
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%a : memref<16xf32>)
  func.call @peek(%res) : (memref<1xf32>) -> ()
  return
}

// @keep may have stored the address of %a (of a view of it) for @peek.
// ACTUAL-LABEL: func.func @address_kept(
// ACTUAL: call @dhir_comm_allgather(
// ACTUAL: mpi.barrier
// CHECK-LABEL: func.func @address_kept(
// CHECK-COUNT-4: needBroadcast = false
func.func @address_kept(%x: memref<16xf32>, %res: memref<1xf32>) {
  %a = memref.alloc() : memref<16xf32>
  %v = memref.subview %a[0] [16] [1] : memref<16xf32> to memref<16xf32, strided<[1]>>
  %c = memref.cast %v : memref<16xf32, strided<[1]>> to memref<16xf32>
  func.call @keep(%c) : (memref<16xf32>) -> ()
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%a : memref<16xf32>)
  func.call @peek(%res) : (memref<1xf32>) -> ()
  memref.dealloc %a : memref<16xf32>
  return
}

// The call can read the global and return a rank-local scalar. The whole
// consumer runs on node zero, so only that node needs the assembled result.
// ACTUAL-LABEL: func.func @call_in_body(
// ACTUAL-NOT: call @dhir_comm_allgather(
// ACTUAL: mpi.barrier
// CHECK-LABEL: func.func @call_in_body(
// CHECK-COUNT-4: localOutputs = array<i64: 0>,{{.*}} needBroadcast = false,{{.*}} partitioned = true
// CHECK: name = "unpartitioned", needBroadcast = false,{{.*}} partitioned = false
// CHECK: call @next
// CHECK-NOT: "dhir.task"
func.func @call_in_body(%x: memref<16xf32>, %out: memref<16xf32>) {
  %g = memref.get_global @state : memref<16xf32>
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%g : memref<16xf32>)
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%x : memref<16xf32>) outs(%out : memref<16xf32>) {
  ^bb0(%e: f32, %o: f32):
    %n = func.call @next() : () -> f32
    %s = arith.addf %e, %n : f32
    linalg.yield %s : f32
  }
  return
}

// In a loop, the call before the op reads what the op wrote in the iteration before.
// ACTUAL-LABEL: func.func @call_before_in_loop(
// ACTUAL: call @dhir_comm_allgather(
// ACTUAL: mpi.barrier
// CHECK-LABEL: func.func @call_before_in_loop(
// CHECK-COUNT-4: needBroadcast = false
func.func @call_before_in_loop(%x: memref<16xf32>, %res: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %g = memref.get_global @state : memref<16xf32>
  scf.for %t = %c0 to %c3 step %c1 {
    func.call @peek(%res) : (memref<1xf32>) -> ()
    linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%g : memref<16xf32>)
  }
  return
}

// Without a loop, that call runs before the op.
// ACTUAL-LABEL: func.func @call_before(
// ACTUAL-NOT: call @dhir_comm_allgather(
// ACTUAL: mpi.barrier
// CHECK-LABEL: func.func @call_before(
// CHECK-COUNT-4: needBroadcast = false
// CHECK-NOT:     needBroadcast = true
func.func @call_before(%x: memref<16xf32>, %res: memref<1xf32>) {
  %g = memref.get_global @state : memref<16xf32>
  func.call @peek(%res) : (memref<1xf32>) -> ()
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%g : memref<16xf32>)
  return
}

// The load goes through a pointer to %a.
// ACTUAL-LABEL: func.func @pointer_reader(
// ACTUAL: call @dhir_comm_allgather(
// ACTUAL: mpi.barrier
// CHECK-LABEL: func.func @pointer_reader(
// CHECK-COUNT-4: needBroadcast = false
func.func @pointer_reader(%x: memref<16xf32>, %res: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<16xf32>
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%a : memref<16xf32>)
  %address = memref.extract_aligned_pointer_as_index %a : memref<16xf32> -> index
  %int = arith.index_cast %address : index to i64
  %pointer = llvm.inttoptr %int : i64 to !llvm.ptr
  %v = llvm.load %pointer : !llvm.ptr -> f32
  memref.store %v, %res[%c0] : memref<1xf32>
  memref.dealloc %a : memref<16xf32>
  return
}

// The load goes through a pointer to another buffer, and nothing takes the address of %a.
// ACTUAL-LABEL: func.func @pointer_other(
// ACTUAL-NOT: call @dhir_comm_allgather(
// ACTUAL: mpi.barrier
// CHECK-LABEL: func.func @pointer_other(
// CHECK-COUNT-8: needBroadcast = false
// CHECK-NOT:     needBroadcast = true
func.func @pointer_other(%x: memref<16xf32>, %b: memref<16xf32>, %out: memref<16xf32>, %res: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<16xf32>
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%a : memref<16xf32>)
  %address = memref.extract_aligned_pointer_as_index %b : memref<16xf32> -> index
  %int = arith.index_cast %address : index to i64
  %pointer = llvm.inttoptr %int : i64 to !llvm.ptr
  %v = llvm.load %pointer : !llvm.ptr -> f32
  memref.store %v, %res[%c0] : memref<1xf32>
  linalg.add ins(%a, %x : memref<16xf32>, memref<16xf32>) outs(%out : memref<16xf32>)
  memref.dealloc %a : memref<16xf32>
  return
}
