// REQUIRES: tier0
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --affine-to-dhir | FileCheck %s
// CHECK-LABEL: func.func @sibling
// CHECK: memref.extract_aligned_pointer_as_index
// CHECK: scf.for
// CHECK-NOT: dhir.replicate
// CHECK: memref.store
// CHECK: "dhir.replicate"
// CHECK-NOT: dhir.replicate
func.func @sibling(%out: memref<8xi64>, %other: memref<8xi64>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %p = memref.extract_aligned_pointer_as_index %out : memref<8xi64> -> index
  %v = arith.index_cast %p : index to i64
  scf.for %i = %c0 to %c8 step %c1 {
    memref.store %v, %out[%i] : memref<8xi64>
  }
  scf.for %i = %c0 to %c8 step %c1 {
    %n = arith.index_cast %i : index to i64
    memref.store %n, %other[%i] : memref<8xi64>
  }
  return
}

// CHECK-LABEL: func.func @nested
// CHECK-NOT: dhir.replicate
func.func @nested(%out: memref<8x8xi64>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  scf.for %i = %c0 to %c8 step %c1 {
    scf.for %j = %c0 to %c8 step %c1 {
      %p = memref.extract_aligned_pointer_as_index %out : memref<8x8xi64> -> index
      %v = arith.index_cast %p : index to i64
      memref.store %v, %out[%i, %j] : memref<8x8xi64>
    }
  }
  return
}

// CHECK-LABEL: func.func @metadata
// CHECK-NOT: dhir.replicate
func.func @metadata(%input: memref<8xi64, strided<[?], offset: ?>>, %out: memref<8xi64>, %select: i1) {
  %base, %offset, %size, %stride = memref.extract_strided_metadata %input : memref<8xi64, strided<[?], offset: ?>> -> memref<i64>, index, index, index
  %chosen = arith.select %select, %offset, %stride : index
  %v = arith.index_cast %chosen : index to i64
  affine.for %i = 0 to 8 {
    affine.store %v, %out[%i] : memref<8xi64>
  }
  return
}

// A load from private mutable storage is not proof of a common value.
// CHECK-LABEL: func.func @mutable
// CHECK-NOT: dhir.replicate
func.func @mutable(%out: memref<8xi64>) {
  %c0 = arith.constant 0 : index
  %tmp = memref.alloca() : memref<1xi64>
  %p = memref.extract_aligned_pointer_as_index %out : memref<8xi64> -> index
  %v = arith.index_cast %p : index to i64
  memref.store %v, %tmp[%c0] : memref<1xi64>
  %x = memref.load %tmp[%c0] : memref<1xi64>
  affine.for %i = 0 to 8 {
    affine.store %x, %out[%i] : memref<8xi64>
  }
  return
}
