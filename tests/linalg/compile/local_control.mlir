// REQUIRES: tier0
// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s
// The producer supplies the whole buffer to every possible local reader.
// A branch on an address cannot itself contain distributed work.
// CHECK-LABEL: func.func @conditional_reader
// CHECK-DAG: call @dhir_comm_allgather
// CHECK-DAG: %[[PRED:.*]] = arith.cmpi ne
// CHECK: scf.if %[[PRED]]
// CHECK-NOT: mpi.
// CHECK-NOT: call @dhir_comm_
// CHECK: memref.store
// CHECK: mpi.barrier
func.func @conditional_reader(%a: memref<8xf32>, %b: memref<8xf32>) {
  %t = memref.alloc() : memref<8xf32>
  linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%t : memref<8xf32>)
  %pa = memref.extract_aligned_pointer_as_index %a : memref<8xf32> -> index
  %pb = memref.extract_aligned_pointer_as_index %b : memref<8xf32> -> index
  %local = arith.cmpi ne, %pa, %pb : index
  scf.if %local {
    linalg.mul ins(%t, %t : memref<8xf32>, memref<8xf32>) outs(%b : memref<8xf32>)
  }
  memref.dealloc %t : memref<8xf32>
  return
}

// These bounds execute 255 iterations with unsigned comparison and none
// with signed comparison. Rebuilding the direct loop must preserve its mode.
// CHECK-LABEL: func.func @unsigned_control
// CHECK: scf.for unsigned
// CHECK: mpi.barrier
func.func @unsigned_control(%a: memref<8xf32>, %b: memref<8xf32>) {
  %lo = arith.constant 0 : i8
  %hi = arith.constant -1 : i8
  %step = arith.constant 1 : i8
  scf.for unsigned %i = %lo to %hi step %step : i8 {
    linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%b : memref<8xf32>)
  }
  return
}
