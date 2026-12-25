// REQUIRES: tier0
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi | FileCheck %s
// The direct stage may split X independently of the two scalar copies.
// A and B can be the same allocation, so both arms must read B after writing A.
// CHECK-LABEL: func.func @serial_order
// CHECK: memref.load %arg0[
// CHECK-NOT: memref.load %arg2[
// CHECK: memref.store {{.*}}, %arg1[
// CHECK: memref.load %arg2[
// CHECK: memref.store {{.*}}, %arg3[
// CHECK: } else {
// CHECK: memref.load %arg0[
// CHECK: memref.store {{.*}}, %arg1[
// CHECK: memref.load %arg2[
// CHECK: memref.store {{.*}}, %arg3[
func.func @serial_order(%s: memref<1xi32>, %a: memref<1xi32>, %b: memref<1xi32>, %c: memref<1xi32>, %x: memref<8xi32>) {
  %z = arith.constant 0 : index
  %seven = arith.constant 7 : i32
  %v = memref.load %s[%z] : memref<1xi32>
  memref.store %v, %a[%z] : memref<1xi32>
  %w = memref.load %b[%z] : memref<1xi32>
  memref.store %w, %c[%z] : memref<1xi32>
  affine.for %i = 0 to 8 {
    affine.store %seven, %x[%i] : memref<8xi32>
  }
  return
}
