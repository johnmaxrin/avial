// REQUIRES: tier0
// DHIR-CATEGORY: linalg-partitioning (writes in an op's body to unknown memory; AN-27)
// A write effect on no particular value writes unknown memory; a write through an !llvm.ptr, or by a call that takes
// one, cannot be traced to a memref. Each may go to any buffer the body uses, which then is an output of the op's
// task, and the op is not distributed. cf.assert's effect only keeps it in place (body_writes.mlir @none).
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --linalg-to-dhir | FileCheck %s

#id = affine_map<(i) -> (i)>

// vector.print declares a write on no particular value.
// CHECK-LABEL: func.func @valueless_write(
// CHECK-SAME:    %[[A:[^:]*]]: memref<8xf32>, %[[O:[^:]*]]: memref<8xf32>, %[[S:[^:]*]]: memref<8xf32>
// CHECK:         "dhir.task"(%[[A]], %[[O]], %[[S]], %[[O]], %[[S]])
// CHECK-SAME:      operandSegmentSizes = array<i32: 1, 2, 2>
// CHECK:           vector.print
// CHECK:         partitioned = false
// CHECK-NOT:     partitioned = true
func.func @valueless_write(%a: memref<8xf32>, %o: memref<8xf32>, %s: memref<8xf32>) {
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%a : memref<8xf32>) outs(%o : memref<8xf32>) {
  ^bb0(%x: f32, %y: f32):
    %i = linalg.index 0 : index
    vector.print %x : f32
    %v = memref.load %s[%i] : memref<8xf32>
    %z = arith.addf %x, %v : f32
    linalg.yield %z : f32
  }
  return
}

// A store through the pointer of %s.
// CHECK-LABEL: func.func @pointer_write(
// CHECK-SAME:    %[[A:[^:]*]]: memref<8xf32>, %[[O:[^:]*]]: memref<8xf32>, %[[S:[^:]*]]: memref<8xf32>
// CHECK:         "dhir.task"(%[[A]], %[[O]], %[[S]], %[[O]], %[[S]])
// CHECK-SAME:      operandSegmentSizes = array<i32: 1, 2, 2>
// CHECK:           llvm.store
// CHECK:         partitioned = false
// CHECK-NOT:     partitioned = true
func.func @pointer_write(%a: memref<8xf32>, %o: memref<8xf32>, %s: memref<8xf32>) {
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%a : memref<8xf32>) outs(%o : memref<8xf32>) {
  ^bb0(%x: f32, %y: f32):
    %addr = memref.extract_aligned_pointer_as_index %s : memref<8xf32> -> index
    %int = arith.index_cast %addr : index to i64
    %p = llvm.inttoptr %int : i64 to !llvm.ptr
    llvm.store %x, %p : f32, !llvm.ptr
    linalg.yield %x : f32
  }
  return
}

llvm.func @use(!llvm.ptr)

// A call (no effect interface) that takes the pointer of %s may write through it.
// CHECK-LABEL: func.func @pointer_call(
// CHECK-SAME:    %[[A:[^:]*]]: memref<8xf32>, %[[O:[^:]*]]: memref<8xf32>, %[[S:[^:]*]]: memref<8xf32>
// CHECK:         "dhir.task"(%[[A]], %[[O]], %[[S]], %[[O]], %[[S]])
// CHECK-SAME:      operandSegmentSizes = array<i32: 1, 2, 2>
// CHECK:           llvm.call @use
// CHECK:         partitioned = false
// CHECK-NOT:     partitioned = true
func.func @pointer_call(%a: memref<8xf32>, %o: memref<8xf32>, %s: memref<8xf32>) {
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%a : memref<8xf32>) outs(%o : memref<8xf32>) {
  ^bb0(%x: f32, %y: f32):
    %addr = memref.extract_aligned_pointer_as_index %s : memref<8xf32> -> index
    %int = arith.index_cast %addr : index to i64
    %p = llvm.inttoptr %int : i64 to !llvm.ptr
    llvm.call @use(%p) : (!llvm.ptr) -> ()
    linalg.yield %x : f32
  }
  return
}
