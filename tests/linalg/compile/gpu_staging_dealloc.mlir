// REQUIRES: tier0
// DHIR-CATEGORY: memory
// dhir-to-mpi gives each operand of a GPU task a device buffer, which is freed
// after the result is copied back, on the rank that runs the task; so is the
// host buffer of an operand that is not contiguous (here %a).
// RUN: %dhir_opt %s %config_2_gpu --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi --skip-mpi-init | FileCheck %s

// CHECK-LABEL: func.func @add(
// CHECK:         scf.if
// CHECK:           %[[DO:.*]] = gpu.alloc () : memref<8x16xf32>
// CHECK:           %[[HOST:.*]] = memref.alloc() : memref<8x16xf32>
// CHECK:           %[[DA:.*]] = gpu.alloc () : memref<8x16xf32>
// CHECK:           gpu.memcpy %[[DA]], %[[HOST]]
// CHECK:           %[[DB:.*]] = gpu.alloc () : memref<8x16xf32>
// CHECK:           gpu.launch_func
// CHECK-NEXT:      gpu.memcpy %{{.*}}, %[[DO]]
// CHECK-NEXT:      gpu.dealloc %[[DO]]
// CHECK-NEXT:      gpu.dealloc %[[DA]]
// CHECK-NEXT:      memref.dealloc %[[HOST]]
// CHECK-NEXT:      gpu.dealloc %[[DB]]
// CHECK-NEXT:    }
func.func @add(%a: memref<16x16xf32, strided<[32, 1]>>, %b: memref<16x16xf32>, %o: memref<16x16xf32>) {
  linalg.add ins(%a, %b : memref<16x16xf32, strided<[32, 1]>>, memref<16x16xf32>) outs(%o : memref<16x16xf32>)
  return
}
