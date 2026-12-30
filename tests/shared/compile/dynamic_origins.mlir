// REQUIRES: tier0
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --affine-to-dhir --std-to-dhir -o %t
// RUN: FileCheck %s --input-file=%t
// RUN: %dhir_opt %t %configs/system_config_2_cpu.json --lower-replicate --lower-converge --dhir-to-mpi --print-local-workshare-decisions -o /dev/null 2>&1 | FileCheck %s --check-prefix=LOCAL
// RUN: sed 's/arith.cmpi sge/arith.cmpi sle/' %t > %t.bad
// RUN: not %dhir_opt %t.bad %configs/system_config_2_cpu.json --lower-replicate 2>&1 | FileCheck %s --check-prefix=BAD
// BAD: cannot prove complete transfer interval
// LOCAL: [local-workshare] accepted

// The inner loop can be empty. Check both signed endpoints before
// distributing the outer dimension, and preserve the ordered fallback.
// CHECK: %[[LOW:.*]] = arith.cmpi sge, %arg1, %{{.*}} : index
// CHECK: %[[DIM:.*]] = memref.dim %arg0,
// CHECK: %[[HIGH:.*]] = arith.cmpi sle, %arg2, %[[DIM]] : index
// CHECK: %[[OK:.*]] = arith.andi %[[LOW]], %[[HIGH]]
// CHECK: scf.if %[[OK]] {
// CHECK: "dhir.replicate"
// CHECK: } else {
// CHECK-NOT: "dhir.replicate"
// CHECK: memref.store
func.func @rect(%out: memref<?x?xi32>, %lo: index, %hi: index, %n: index) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %val = arith.constant 42 : i32
  scf.for %j = %lo to %hi step %one {
    scf.for %i = %zero to %n step %one {
      memref.store %val, %out[%i, %j] : memref<?x?xi32>
    }
  }
  return
}
