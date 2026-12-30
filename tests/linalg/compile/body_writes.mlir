// REQUIRES: tier0
// DHIR-CATEGORY: linalg-partitioning (buffers written only in an op's body)
// What an op's body writes is an output of its task, or the other nodes would not receive it; and since the part each
// node would write is unknown, the op is not distributed.
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --linalg-to-dhir --distribute-min-work=0 --verify-diagnostics | FileCheck %s
// RUN: sed '/expected-/d' %s > %t.gpu
// RUN: %dhir_opt %t.gpu %config_2_gpu --linalg-to-dhir --distribute-min-work=0 -o /dev/null 2>&1 | FileCheck %s --check-prefix=GPU --implicit-check-not='warning:'
// GPU: warning: DHIR distribution fallback to logical node 0 for 'linalg.generic' in @store
// GPU: warning: DHIR distribution fallback to ordered execution for 'linalg.generic' in @traced (cannot establish scalar sources for a root GPU task)
// GPU: warning: DHIR distribution fallback to ordered execution for 'linalg.generic' in @none (cannot establish scalar sources for a root GPU task)

#id = affine_map<(i) -> (i)>

func.func private @opaque(memref<8xf32>, f32)
func.func private @scalar(f32) -> f32

// A store. The op after it reads its rows of %side on every node, so %side is broadcast; the caller gets %o from node 0.
// CHECK-LABEL: func.func @store(
// CHECK-SAME:    %[[A:[^:]*]]: memref<8xf32>, %[[O:[^:]*]]: memref<8xf32>, %[[SIDE:[^:]*]]: memref<8xf32>
// CHECK:         "dhir.task"(%[[A]], %[[O]], %[[SIDE]], %[[O]], %[[SIDE]])
// CHECK-SAME:      <{localOutputs = array<i64: 0, 1>, name = "unpartitioned", needBroadcast = false, operandSegmentSizes = array<i32: 1, 2, 2, 0>
// CHECK-SAME:      partitioned = false
// CHECK:           memref.store
// CHECK-COUNT-4: partitioned = true
func.func @store(%a: memref<8xf32>, %o: memref<8xf32>, %side: memref<8xf32>, %p: memref<8xf32>) {
  // expected-warning @below {{fallback to logical node 0 for 'linalg.generic' in @store (cannot partition side writes in the payload)}}
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%a : memref<8xf32>) outs(%o : memref<8xf32>) {
  ^bb0(%x: f32, %y: f32):
    %i = linalg.index 0 : index
    memref.store %x, %side[%i] : memref<8xf32>
    linalg.yield %x : f32
  }
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%side : memref<8xf32>) outs(%p : memref<8xf32>) {
  ^bb0(%x: f32, %y: f32):
    linalg.yield %x : f32
  }
  return
}

// A store through a view of either of two buffers, and a call that may write the buffer it takes.
// CHECK-LABEL: func.func @traced(
// CHECK-SAME:    %[[A:[^:]*]]: memref<8xf32>, %[[O:[^:]*]]: memref<8xf32>, %[[S:[^:]*]]: memref<8xf32>, %[[T:[^:]*]]: memref<8xf32>, %[[U:[^:]*]]: memref<8xf32>
// CHECK:         "dhir.task"(%[[A]], %[[O]], %[[T]], %[[S]], %[[U]], %[[O]], %[[T]], %[[S]], %[[U]])
// CHECK-SAME:      operandSegmentSizes = array<i32: 1, 4, 4, 0>
// CHECK-SAME:      partitioned = false
func.func @traced(%a: memref<8xf32>, %o: memref<8xf32>, %s: memref<8xf32>, %t: memref<8xf32>, %u: memref<8xf32>,
                  %c: i1) {
  %c0 = arith.constant 0 : index
  // expected-warning @below {{fallback to logical node 0 for 'linalg.generic' in @traced (cannot establish scalar sources for distributed execution)}}
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%a : memref<8xf32>) outs(%o : memref<8xf32>) {
  ^bb0(%x: f32, %y: f32):
    %i = linalg.index 0 : index
    %m = arith.select %c, %s, %t : memref<8xf32>
    %v = memref.subview %m[%i] [1] [1] : memref<8xf32> to memref<1xf32, strided<[1], offset: ?>>
    memref.store %x, %v[%c0] : memref<1xf32, strided<[1], offset: ?>>
    func.call @opaque(%u, %x) : (memref<8xf32>, f32) -> ()
    linalg.yield %x : f32
  }
  return
}

// An opaque scalar call may return a different value on each node even
// when it writes no named buffer. Preserve the call and print on node zero.
// CHECK-LABEL: func.func @none(
// CHECK: name = "unpartitioned",{{.*}} partitioned = false
// CHECK: call @scalar
// CHECK: vector.print
// CHECK-NOT: "dhir.task"
func.func @none(%a: memref<8xf32>, %o: memref<8xf32>, %s: memref<8xf32>) {
  %c8 = arith.constant 8 : index
  %c0 = arith.constant 0 : index
  // expected-warning @below {{fallback to logical node 0 for 'linalg.generic' in @none (cannot establish scalar sources for distributed execution)}}
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%a : memref<8xf32>) outs(%o : memref<8xf32>) {
  ^bb0(%x: f32, %y: f32):
    %i = linalg.index 0 : index
    %ok = arith.cmpi ult, %i, %c8 : index
    cf.assert %ok, "index out of range"
    %tmp = memref.alloca() : memref<1xf32>
    %r = func.call @scalar(%x) : (f32) -> f32
    memref.store %r, %tmp[%c0] : memref<1xf32>
    %v = memref.load %tmp[%c0] : memref<1xf32>
    %w = memref.load %s[%i] : memref<8xf32>
    vector.print %w : f32
    %z = arith.addf %v, %w : f32
    linalg.yield %z : f32
  }
  return
}
