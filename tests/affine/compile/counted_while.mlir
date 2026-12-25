// REQUIRES: tier0
// An unsigned loop with an exit value and a derived result. Zero trips
// return the original lower bound, including when it exceeds the upper bound.
// RUN: not %dhir_opt %s %config_4_cpu --affine-to-dhir -canonicalize 2>&1 | FileCheck %s --check-prefix=CONFLICT
// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir | %dhir_opt -canonicalize | FileCheck %s
// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir --uplift-while-to-for=false | FileCheck %s --check-prefix=OFF
// CONFLICT: cannot be combined
// CHECK: %[[NINE:.*]] = arith.constant 9 : i32
// CHECK: memref.store %[[NINE]]
// OFF: scf.while
func.func @zero(%a: memref<4xi32>) {
  %lb = arith.constant 8 : i32
  %ub = arith.constant 1 : i32
  %step = arith.constant 2 : i32
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %r:2 = scf.while (%i = %lb) : (i32) -> (i32, i32) {
    %plus = arith.addi %i, %ub : i32
    %go = arith.cmpi ult, %i, %ub : i32
    scf.condition(%go) %i, %plus : i32, i32
  } do {
  ^bb0(%i: i32, %v: i32):
    scf.for %j = %c0 to %c4 step %c1 {
      memref.store %v, %a[%j] : memref<4xi32>
    }
    %next = arith.addi %i, %step : i32
    scf.yield %next : i32
  }
  memref.store %r#1, %a[%c0] : memref<4xi32>
  return
}
