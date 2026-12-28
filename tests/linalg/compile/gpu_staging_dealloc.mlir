// REQUIRES: tier0
// DHIR-CATEGORY: memory
// The host copy of an operand of a GPU task that is not contiguous (here %a) is
// freed after the task, on the rank that runs it. Device memory belongs to the
// runtime library.
// RUN: %dhir_opt %s %config_2_gpu --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi --skip-mpi-init | FileCheck %s

// CHECK-LABEL: func.func @add(
// CHECK:         scf.if
// CHECK:           %[[HOST:.*]] = memref.alloc() : memref<8x16xf32>
// CHECK:           gpu.launch_func
// CHECK-NEXT:      func.call @dhir_gpu_task_done()
// CHECK-NEXT:      memref.dealloc %[[HOST]]
// CHECK-NEXT:    }
func.func @add(%a: memref<16x16xf32, strided<[32, 1]>>, %b: memref<16x16xf32>, %o: memref<16x16xf32>) {
  linalg.add ins(%a, %b : memref<16x16xf32, strided<[32, 1]>>, memref<16x16xf32>) outs(%o : memref<16x16xf32>)
  return
}
