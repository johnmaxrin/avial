// REQUIRES: tier0
// DHIR-CATEGORY: memory
// dhir-to-mpi stages each operand of a GPU task through a host buffer and a
// device buffer; both are freed after the result is copied back, on the rank
// that runs the task.
// RUN: %dhir_opt %s %config_2_gpu --linalg-to-dhir --allow-gpu-nodes --std-to-dhir --dhir-to-mpi --skip-mpi-init | FileCheck %s

// CHECK-LABEL: func.func @add(
// CHECK:         scf.if
// CHECK:           %[[HOST:.*]] = memref.alloc() : memref<8x16xf32>
// CHECK:           %[[DEV:.*]] = gpu.alloc () : memref<8x16xf32>
// CHECK:           gpu.memcpy %[[DEV]], %[[HOST]]
// CHECK-COUNT-2:   gpu.alloc
// CHECK:           gpu.memcpy %[[HOST]], %[[DEV]]
// CHECK-NEXT:      memref.copy %[[HOST]], %subview
// CHECK-NEXT:      gpu.dealloc %[[DEV]]
// CHECK-NEXT:      memref.dealloc %[[HOST]]
// CHECK-COUNT-2:   gpu.dealloc
// CHECK-NEXT:      memref.dealloc
// CHECK-NEXT:    }
func.func @add(%a: memref<16x16xf32>, %b: memref<16x16xf32>, %o: memref<16x16xf32>) {
  linalg.add ins(%a, %b : memref<16x16xf32>, memref<16x16xf32>) outs(%o : memref<16x16xf32>)
  return
}
