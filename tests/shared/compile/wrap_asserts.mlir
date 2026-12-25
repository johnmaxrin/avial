// REQUIRES: tier0
// DHIR-CATEGORY: llvm-lowering
// dhir-wrap-asserts moves a cf.assert out of a single-block region (an scf.for
// body, a memref.alloca_scope) into an scf.execute_region, and leaves one that
// may split its block alone. dhir-lower-to-llvm then lowers them all to a
// branch to an abort.

// RUN: %dhir_opt %s --dhir-wrap-asserts | FileCheck %s
// RUN: %dhir_opt %s --pass-pipeline="builtin.module(dhir-lower-to-llvm)" | FileCheck %s --check-prefix=LLVM

// CHECK-LABEL: func.func @in_loop
// CHECK: scf.for
// CHECK: arith.cmpi
// CHECK-NEXT: scf.execute_region {
// CHECK-NEXT: cf.assert %{{.*}}, "index out of range"
// CHECK-NEXT: scf.yield
// CHECK-NEXT: }
// CHECK-NEXT: memref.load

// CHECK-LABEL: func.func @in_alloca_scope
// CHECK: memref.alloca_scope {
// CHECK-NEXT: scf.execute_region {
// CHECK-NEXT: cf.assert %{{.*}}, "in scope"

// CHECK-LABEL: func.func @in_function
// CHECK-NOT: scf.execute_region
// CHECK: cf.assert %{{.*}}, "at function level"

// LLVM-NOT: cf.assert
// LLVM-NOT: scf.
// LLVM-LABEL: llvm.func @in_loop
// LLVM: llvm.call @abort()
// LLVM-LABEL: llvm.func @in_alloca_scope
// LLVM: llvm.call @abort()
// LLVM-LABEL: llvm.func @in_function
// LLVM: llvm.call @abort()

func.func @in_loop(%table: memref<7xf32>, %ids: memref<6xindex>, %out: memref<6xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c6 = arith.constant 6 : index
  %c7 = arith.constant 7 : index
  scf.for %i = %c0 to %c6 step %c1 {
    %id = memref.load %ids[%i] : memref<6xindex>
    %ok = arith.cmpi slt, %id, %c7 : index
    cf.assert %ok, "index out of range"
    %v = memref.load %table[%id] : memref<7xf32>
    memref.store %v, %out[%i] : memref<6xf32>
  }
  return
}

func.func @in_alloca_scope(%ok: i1) {
  memref.alloca_scope {
    cf.assert %ok, "in scope"
  }
  return
}

func.func @in_function(%ok: i1) {
  cf.assert %ok, "at function level"
  return
}
