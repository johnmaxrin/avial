// REQUIRES: tier0
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --affine-to-dhir -o %t.selected
// RUN: FileCheck %s --input-file=%t.selected
// RUN: %dhir_opt %t.selected %configs/system_config_2_cpu.json --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi -o %t.ok
// RUN: sed 's/arith.cmpi sle/arith.cmpi sgt/' %t.selected > %t.reversed
// RUN: not %dhir_opt %t.reversed %configs/system_config_2_cpu.json --std-to-dhir --lower-replicate -o %t.bad 2>&1 | FileCheck %s --check-prefix=BAD
// BAD: cannot prove complete transfer interval

// A zero-trip inner loop makes rows > dim(out, 0) valid source IR. Only the
// guarded arm may construct complete row slabs. No alias vote is required.
// CHECK-LABEL: func.func @maybe_empty
// CHECK-NOT: dhir.all_disjoint
// CHECK: %[[D:.*]] = memref.dim %arg0,
// CHECK: %[[P:.*]] = arith.cmpi sle, %arg1, %[[D]] : index
// CHECK: scf.if %[[P]] {
// CHECK: "dhir.replicate"
// CHECK: } else {
// CHECK-NOT: dhir.replicate
// CHECK: scf.for
// CHECK: scf.for
// CHECK: memref.store
// CHECK: dhir.serialReplicated
func.func @maybe_empty(%out: memref<?x?xi32>, %rows: index, %cols: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %v = arith.constant 7 : i32
  scf.for %i = %c0 to %rows step %c1 {
    scf.for %j = %c0 to %cols step %c1 {
      memref.store %v, %out[%i, %j] : memref<?x?xi32>
    }
  }
  return
}
