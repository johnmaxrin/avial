// REQUIRES: tier0
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --affine-to-dhir --std-to-dhir --lower-replicate -o %t
// RUN: %dhir_opt %t %configs/system_config_2_cpu.json --lower-converge --dhir-to-mpi --print-ownership -o %t.mid 2>&1 | FileCheck %s --check-prefix=PLAN
// RUN: FileCheck %s --input-file=%t.mid

// The peer must preserve untouched columns. Each iteration changes only
// one common column of a moving row interval, so exchange that column.
// PLAN: placement=preheader action=refresh fields=1
// PLAN-COUNT-2: placement=inline action=allgather-column
// CHECK-LABEL: func.func @one_column
// CHECK: call @dhir_comm_bcast(
// CHECK: scf.for
// CHECK-NOT: call @dhir_comm_bcast(
// CHECK: %[[VALID:.*]] = arith.cmpi ult, %arg2,
// CHECK: %[[COUNT:.*]] = arith.index_castui %[[VALID]] : i1 to index
// CHECK: %[[ZERO:.*]] = arith.constant 0 : index
// CHECK: %[[EMPTY:.*]] = arith.cmpi eq, %[[COUNT]], %[[ZERO]]
// CHECK: %[[OFFSET:.*]] = arith.select %[[EMPTY]], %[[ZERO]], %arg2
// CHECK: %[[COL:.*]] = memref.subview %{{.*}}[0, %[[OFFSET]]] [%{{.*}}, %[[COUNT]]]
// CHECK: memref.copy %[[COL]], %[[PACKED:.*]] :
// CHECK: call @dhir_comm_allgather_rows(
// CHECK: memref.copy %[[PACKED]], %[[COL]] :
// CHECK: memref.dealloc %[[PACKED]]
func.func @one_column(%out: memref<?x?xi32>, %n: index, %col: index) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %val = arith.constant 42 : i32
  scf.for %t = %zero to %n step %one {
    scf.for %i = %t to %n step %one {
      memref.store %val, %out[%i, %col] : memref<?x?xi32>
    }
  }
  return
}

// A second store outside that column requires publication of every
// modified row. The same authority check still applies to old bytes.
// PLAN: placement=preheader action=refresh fields=1
// PLAN-NOT: action=allgather-column
// PLAN-COUNT-2: placement=inline action=allgather{{$}}
// CHECK-LABEL: func.func @two_columns
// CHECK: call @dhir_comm_bcast(
// CHECK: scf.for
// CHECK-NOT: memref.copy
// CHECK: call @dhir_comm_allgather_rows(
func.func @two_columns(%out: memref<?x?xi32>, %n: index, %col: index) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %val = arith.constant 42 : i32
  scf.for %t = %zero to %n step %one {
    scf.for %i = %t to %n step %one {
      memref.store %val, %out[%i, %col] : memref<?x?xi32>
      memref.store %val, %out[%i, %zero] : memref<?x?xi32>
    }
  }
  return
}
