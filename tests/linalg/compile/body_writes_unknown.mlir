// REQUIRES: tier0
// DHIR-CATEGORY: linalg-partitioning (writes in an op's body to unknown memory)
// A write effect on no particular value writes unknown memory; a write through an !llvm.ptr, or by a call that takes
// one, cannot be traced to a memref. Each may go to any buffer the body uses and to the op's own operands, which
// then are outputs of the op's task (so that dhir-to-mpi communicates them), and the op is not distributed.
// cf.assert's and vector.print's effects only keep them in place (body_writes.mlir @none).
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --linalg-to-dhir | FileCheck %s
// RUN: not %dhir_opt %s %configs/system_config_4_cpu.json --linalg-to-dhir --std-to-dhir --dhir-to-mpi --skip-mpi-init 2>&1 | FileCheck %s --check-prefix=UNSAFE
// RUN: sed '/^func.func @valueless_write/,/^}/d' %s > %t.safe.mlir
// RUN: %dhir_opt %t.safe.mlir %configs/system_config_4_cpu.json --linalg-to-dhir --std-to-dhir --dhir-to-mpi --skip-mpi-init \
// RUN:   | FileCheck %s --check-prefix=MPI
// tests/linalg/handwritten/body_pointer_write.mlir runs a write through a pointer end to end.

#id = affine_map<(i) -> (i)>

// mpi.barrier's effects are on no particular value: it stands for any op that writes unknown memory.
// CHECK-LABEL: func.func @valueless_write(
// CHECK-SAME:    %[[A:[^:]*]]: memref<8xf32>, %[[O:[^:]*]]: memref<8xf32>, %[[S:[^:]*]]: memref<8xf32>
// CHECK:         "dhir.task"(%[[A]], %[[O]], %[[S]], %[[A]], %[[O]], %[[S]], %[[A]])
// CHECK-SAME:      operandSegmentSizes = array<i32: 1, 3, 3, 0>
// CHECK-SAME:      partitioned = false
// CHECK:           mpi.barrier
// CHECK-NOT:     partitioned = true
// A world barrier inside a root-only task would leave other ranks waiting.
// UNSAFE: error: 'mpi.barrier' op cannot prove uniform control flow across MPI ranks
func.func @valueless_write(%a: memref<8xf32>, %o: memref<8xf32>, %s: memref<8xf32>) {
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%a : memref<8xf32>) outs(%o : memref<8xf32>) {
  ^bb0(%x: f32, %y: f32):
    %i = linalg.index 0 : index
    %comm = mpi.comm_world : !mpi.comm
    mpi.barrier(%comm)
    %v = memref.load %s[%i] : memref<8xf32>
    %z = arith.addf %x, %v : f32
    linalg.yield %z : f32
  }
  return
}

// A store through the pointer of %s.
// CHECK-LABEL: func.func @pointer_write(
// CHECK-SAME:    %[[A:[^:]*]]: memref<8xf32>, %[[O:[^:]*]]: memref<8xf32>, %[[S:[^:]*]]: memref<8xf32>
// CHECK:         "dhir.task"(%[[A]], %[[O]], %[[S]], %[[A]], %[[O]], %[[S]], %[[A]])
// CHECK-SAME:      operandSegmentSizes = array<i32: 1, 3, 3, 0>
// CHECK-SAME:      partitioned = false
// CHECK:           llvm.store
// CHECK-NOT:     partitioned = true
// MPI-LABEL:   func.func @pointer_write(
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
// CHECK:         "dhir.task"(%[[A]], %[[O]], %[[S]], %[[A]], %[[O]], %[[S]], %[[A]])
// CHECK-SAME:      operandSegmentSizes = array<i32: 1, 3, 3, 0>
// CHECK-SAME:      partitioned = false
// CHECK:           llvm.call @use
// CHECK-NOT:     partitioned = true
// MPI-LABEL:   func.func @pointer_call(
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
