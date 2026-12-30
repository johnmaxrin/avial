// REQUIRES: tier0
// DHIR-CATEGORY: depgraph-regression
// RUN: %dhir_opt %s --dhir-attach-topology=config=%configs/system_config_1_cpu.json --dhir-pipeline="linalg-to-dhir std-to-dhir dhir-to-mpi" | FileCheck %s --implicit-check-not=dhir.task

// CHECK-LABEL: func.func @f(
// CHECK: scf.for
// CHECK: %[[V0:.*]] = memref.subview %arg0
// CHECK: memref.store {{.*}}, %[[V0]]
// CHECK: %[[RES:.*]] = scf.for {{.*}} iter_args(%[[ACC:.*]] = %c0) -> (index)
// CHECK: %[[V1:.*]] = memref.subview %arg1
// CHECK: memref.store {{.*}}, %[[V1]]
// CHECK: %[[INC:.*]] = arith.addi %[[ACC]], %c1
// CHECK: scf.yield %[[INC]] : index
// CHECK: memref.load %arg1[%[[RES]]]
// CHECK: mpi.barrier

func.func @f(%a: memref<8xf32>, %b: memref<8xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  scf.for %i = %c0 to %c4 step %c1 {
    linalg.copy ins(%b : memref<8xf32>) outs(%a : memref<8xf32>)
  }
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %c0) -> (index) {
    linalg.copy ins(%a : memref<8xf32>) outs(%b : memref<8xf32>)
    %n = arith.addi %acc, %c1 : index
    scf.yield %n : index
  }
  %v = memref.load %b[%r] : memref<8xf32>
  memref.store %v, %a[%r] : memref<8xf32>
  return
}
