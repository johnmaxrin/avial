// REQUIRES: tier0
// RUN: %dhir_opt %s --dhir-attach-topology=config=%configs/system_config_2_cpu.json --convert-affine-to-dhir='min-work=0' | FileCheck %s --check-prefix=BAND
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

// Interchange brings the marked loop to the outside, where placement
// leaves it serial. The vote must still cover the two arguments used by
// the interchanged band, even though only %c is distributed.
// BAND-LABEL: func.func @serial_band(
// BAND: "dhir.if_disjoint"(%arg0, %arg1, %arg0, %arg2, %arg1, %arg2)
// BAND: affine.load %arg0[%arg3]
// BAND: } {dhir.serialReplicated}
// BAND: "dhir.replicate"(%arg2)
// BAND: }, {
// BAND: affine.load %arg0[%arg4]
func.func @serial_band(%a: memref<8xi32>, %b: memref<8xi32>, %c: memref<8xi32>) {
  affine.for %r = 0 to 8 {
    affine.for %i = 0 to 8 {
      %old = affine.load %a[%i] : memref<8xi32>
      %bias = affine.load %b[%r] : memref<8xi32>
      %next = arith.addi %old, %bias : i32
      affine.store %next, %a[%i] : memref<8xi32>
    } {dhir.serialReplicated}
  }
  affine.for %i = 0 to 8 {
    %idx = arith.index_cast %i : index to i32
    affine.store %idx, %c[%i] : memref<8xi32>
  }
  return
}
