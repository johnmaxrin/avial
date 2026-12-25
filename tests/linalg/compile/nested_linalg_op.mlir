// REQUIRES: tier0
// DHIR-CATEGORY: linalg-partitioning (linalg ops in the body of a linalg op)
// They run as part of the outer op's tasks. Before, they became tasks inside those, with the outputs and the split
// dimension of the function's first linalg op.
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --linalg-to-dhir --distribute-min-work=0 --task-parallel-min-work=0 | FileCheck %s
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --linalg-to-dhir --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=MPI
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=MPI

#i = affine_map<(i) -> (i)>

// MPI-LABEL:     func.func @nested(
// MPI-NOT:       linalg.
// MPI:           arith.mulf
// MPI:           return

// 4 tasks for each of the two outer ops. Only the outer loop starts threads.
// CHECK-LABEL:   func.func @nested(
// CHECK-COUNT-8: "dhir.task"
// CHECK:         scf.parallel
// CHECK-NOT:     scf.parallel
// CHECK:         scf.for
// CHECK:         arith.mulf
// CHECK-NOT:     "dhir.task"
// CHECK:         return
func.func @nested(%a: memref<8xf32>, %out: memref<8xf32>) {
  %c0 = arith.constant 0 : index
  %t = memref.alloc() : memref<8xf32>
  linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%t : memref<8xf32>)
  linalg.generic {indexing_maps = [#i, #i], iterator_types = ["parallel"]}
      ins(%t : memref<8xf32>) outs(%out : memref<8xf32>) {
  ^bb0(%x: f32, %o: f32):
    %s = memref.alloca() : memref<4xf32>
    linalg.fill ins(%x : f32) outs(%s : memref<4xf32>)
    linalg.mul ins(%s, %s : memref<4xf32>, memref<4xf32>) outs(%s : memref<4xf32>)
    %y = memref.load %s[%c0] : memref<4xf32>
    linalg.yield %y : f32
  }
  memref.dealloc %t : memref<8xf32>
  return
}
