// REQUIRES: tier0
// DHIR-CATEGORY: memory
// A buffer read through an alias DHIR's dependency graph must trace (here an
// arith.select of two buffers) is freed only after the last task that reads
// the alias, not after the last task that names the buffer itself.
// RUN: %dhir_opt %s --dhir-bufferize --dhir-attach-topology=config=%config_4_cpu --dhir-pipeline="linalg-to-dhir distribute-min-work=0 std-to-dhir dhir-to-mpi emit-mpi-init=false" | FileCheck %s

// CHECK-LABEL: func.func @select_sum(
// CHECK:         %[[SEL:.*]] = arith.select %arg2, %[[S:[^,]*]], %[[M:[^ ]*]] : memref<16x16xf32>
// CHECK:         %[[SV:.*]] = memref.subview %[[SEL]][12, 0]
// CHECK:         memref.load %[[SV]][
// CHECK-DAG:     memref.dealloc %[[S]] :
// CHECK-DAG:     memref.dealloc %[[M]] :
// CHECK:         return

func.func @select_sum(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>, %c: i1) -> tensor<16x16xf32> {
  %e = tensor.empty() : tensor<16x16xf32>
  %s = linalg.add ins(%a, %b : tensor<16x16xf32>, tensor<16x16xf32>) outs(%e : tensor<16x16xf32>) -> tensor<16x16xf32>
  %e2 = tensor.empty() : tensor<16x16xf32>
  %m = linalg.mul ins(%a, %b : tensor<16x16xf32>, tensor<16x16xf32>) outs(%e2 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %r = arith.select %c, %s, %m : tensor<16x16xf32>
  %e3 = tensor.empty() : tensor<16x16xf32>
  %t = linalg.add ins(%a, %a : tensor<16x16xf32>, tensor<16x16xf32>) outs(%e3 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %e4 = tensor.empty() : tensor<16x16xf32>
  %t2 = linalg.add ins(%t, %a : tensor<16x16xf32>, tensor<16x16xf32>) outs(%e4 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %e5 = tensor.empty() : tensor<16x16xf32>
  %o = linalg.add ins(%r, %t2 : tensor<16x16xf32>, tensor<16x16xf32>) outs(%e5 : tensor<16x16xf32>) -> tensor<16x16xf32>
  return %o : tensor<16x16xf32>
}
