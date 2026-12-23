// REQUIRES: tier0
// DHIR-CATEGORY: parallel-outer + reduction-inner
// Only a loop nest with enough work runs on several OpenMP threads: starting them costs more than a small nest takes.
// A large one keeps parallel only the outer dimensions that it needs for enough iterations to share out; the inner
// ones are scf.for loops, which are vectorized, unlike those of a collapsed OpenMP loop.
// RUN: %dhir_opt %s %configs/system_config_1_cpu.json --linalg-to-dhir --std-to-dhir --dhir-to-mpi | FileCheck %s
// The threshold can be given to the pass and in both interfaces of the pipeline.
// RUN: %dhir_opt %s --dhir-attach-topology=config=%configs/system_config_1_cpu.json --convert-linalg-to-dhir --dhir-parallelize-tasks=min-work=96 | FileCheck %s --check-prefix=MIN96
// RUN: %dhir_opt %s %configs/system_config_1_cpu.json --linalg-to-dhir --task-parallel-min-work=96 -o %t.flag.mlir
// RUN: %dhir_opt %s --pass-pipeline="builtin.module(dhir-attach-topology{config=%configs/system_config_1_cpu.json},dhir-pipeline{linalg-to-dhir task-parallel-min-work=96})" -o %t.option.mlir
// RUN: diff %t.flag.mlir %t.option.mlir
// RUN: FileCheck %s --check-prefix=MIN96 --input-file=%t.flag.mlir
// A GPU task is a kernel whatever its size.
// RUN: %dhir_opt %s --dhir-attach-topology=config=%config_1_gpu --convert-linalg-to-dhir --dhir-parallelize-tasks | FileCheck %s --check-prefix=GPU

#id2 = affine_map<(i, j) -> (i, j)>
#id4 = affine_map<(i, j, k, l) -> (i, j, k, l)>

// 8 x 6 elements, 2 ops each: 96.
// CHECK-LABEL: func.func @small
// CHECK-NOT:     omp.
// CHECK:         arith.addf
// CHECK-NOT:     omp.
// CHECK:         return
// MIN96-LABEL: func.func @small
// MIN96:         scf.parallel
// GPU-LABEL:   func.func @small
// GPU:           scf.parallel (%{{.*}}, %{{.*}}) =
func.func @small(%a: memref<8x6xf32>, %b: memref<8x6xf32>) {
  linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%a : memref<8x6xf32>) outs(%b : memref<8x6xf32>) {
  ^bb0(%x: f32, %o: f32):
    %s = arith.addf %x, %x : f32
    linalg.yield %s : f32
  }
  return
}

// 8 x 5 elements: 80.
// MIN96-LABEL: func.func @smaller
// MIN96-NOT:     scf.parallel
// MIN96:         return
func.func @smaller(%a: memref<8x5xf32>, %b: memref<8x5xf32>) {
  linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%a : memref<8x5xf32>) outs(%b : memref<8x5xf32>) {
  ^bb0(%x: f32, %o: f32):
    %s = arith.addf %x, %x : f32
    linalg.yield %s : f32
  }
  return
}

// The first two dimensions have 512 iterations.
// CHECK-LABEL: func.func @large
// CHECK:         omp.parallel
// CHECK-NEXT:    omp.wsloop
// CHECK-NEXT:    omp.loop_nest (%{{[^,]*}}, %{{[^,]*}}) : index = {{.*}} collapse(2)
// CHECK:         scf.for
// CHECK:         scf.for
// CHECK:         arith.addf
// CHECK:         omp.terminator
func.func @large(%a: memref<8x64x56x56xf32>, %b: memref<8x64x56x56xf32>) {
  linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%a : memref<8x64x56x56xf32>) outs(%b : memref<8x64x56x56xf32>) {
  ^bb0(%x: f32, %o: f32):
    %s = arith.addf %x, %x : f32
    linalg.yield %s : f32
  }
  return
}

// The first dimension has a single iteration, so the second is needed.
// CHECK-LABEL: func.func @one_row
// CHECK:         omp.loop_nest (%{{[^,]*}}, %{{[^,]*}}) : index = {{.*}} collapse(2)
func.func @one_row(%a: memref<1x1000000xf32>, %b: memref<1x1000000xf32>) {
  linalg.copy ins(%a : memref<1x1000000xf32>) outs(%b : memref<1x1000000xf32>)
  return
}

// The loops of the reductions count.
// CHECK-LABEL: func.func @matmul
// CHECK:         omp.loop_nest (%{{[^,]*}}, %{{[^,]*}}) : index = {{.*}} collapse(2)
// CHECK:         scf.for
// CHECK:         arith.mulf
func.func @matmul(%a: memref<8x10000xf32>, %b: memref<10000x4xf32>, %c: memref<8x4xf32>) {
  linalg.matmul ins(%a, %b : memref<8x10000xf32>, memref<10000x4xf32>) outs(%c : memref<8x4xf32>)
  return
}

// 64 x 64 elements are too few for an addition, but not for a call to libm.
// CHECK-LABEL: func.func @add
// CHECK-NOT:     omp.
// CHECK:         return
// CHECK-LABEL: func.func @exp
// CHECK:         omp.parallel
func.func @add(%a: memref<64x64xf32>, %b: memref<64x64xf32>) {
  linalg.add ins(%a, %a : memref<64x64xf32>, memref<64x64xf32>) outs(%b : memref<64x64xf32>)
  return
}
func.func @exp(%a: memref<64x64xf32>, %b: memref<64x64xf32>) {
  linalg.exp ins(%a : memref<64x64xf32>) outs(%b : memref<64x64xf32>)
  return
}

// Each of the 100000 iterations of the reduction outside the parallel loop would start the threads for 5 additions.
// CHECK-LABEL: func.func @reduction_outside
// CHECK-NOT:     omp.
// CHECK:         return
func.func @reduction_outside(%a: memref<100000x5xf32>, %b: memref<5xf32>) {
  linalg.generic {indexing_maps = [#id2, affine_map<(i, j) -> (j)>], iterator_types = ["reduction", "parallel"]}
      ins(%a : memref<100000x5xf32>) outs(%b : memref<5xf32>) {
  ^bb0(%x: f32, %acc: f32):
    %s = arith.addf %x, %acc : f32
    linalg.yield %s : f32
  }
  return
}

// A dynamic size counts as large.
// CHECK-LABEL: func.func @dynamic
// CHECK:         omp.parallel
// CHECK-NEXT:    omp.wsloop
// CHECK-NEXT:    omp.loop_nest (%{{[^,]*}}, %{{[^,]*}}) : index = {{.*}} collapse(2)
func.func @dynamic(%a: memref<4x?xf32>, %b: memref<4x?xf32>) {
  linalg.copy ins(%a : memref<4x?xf32>) outs(%b : memref<4x?xf32>)
  return
}
