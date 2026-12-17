// REQUIRES: tier0
// DHIR-CATEGORY: negative-check
// Only a task's outputs are sent to the other nodes. affine-to-dhir finds the outputs of a loop in its loads and
// stores, so what this memref.copy writes is not one: an error on several nodes, where it would be lost; fine on one.
// RUN: not %dhir_opt %s %configs/system_config_4_cpu.json --affine-to-dhir --std-to-dhir --lower-replicate --dhir-to-mpi -o %t.out 2>&1 | FileCheck %s --check-prefix=ERR
// RUN: %dhir_opt %s %configs/system_config_1_cpu.json --affine-to-dhir --std-to-dhir --lower-replicate --dhir-to-mpi | FileCheck %s

// ERR: error: task writes a buffer of type 'memref<8xf32>' that is not one of its outputs, so the other nodes would not receive it

// CHECK-LABEL: func.func @copy_in_loop(
// CHECK:         memref.copy
func.func @copy_in_loop(%a: memref<8xf32>, %o: memref<8xf32>, %side: memref<8xf32>) {
  affine.for %i = 0 to 8 {
    %x = affine.load %a[%i] : memref<8xf32>
    affine.store %x, %o[%i] : memref<8xf32>
    %from = memref.subview %a[%i] [1] [1] : memref<8xf32> to memref<1xf32, strided<[1], offset: ?>>
    %to = memref.subview %side[%i] [1] [1] : memref<8xf32> to memref<1xf32, strided<[1], offset: ?>>
    memref.copy %from, %to : memref<1xf32, strided<[1], offset: ?>> to memref<1xf32, strided<[1], offset: ?>>
  }
  return
}
