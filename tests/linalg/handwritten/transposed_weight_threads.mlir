// REQUIRES: tier1, mpi
// DHIR-CATEGORY: constant-folding
// A constant weight, transposed at compile time, scales a 4-D tensor whose rows two ranks share, each with two OpenMP
// threads: the outer three dimensions of the loop nest are an OpenMP loop, the innermost a sequential one in it.
// RUN: env OMP_NUM_THREADS=2 DHIR_TASK_PARALLEL_MIN_WORK=32768 %run_mpi %s --driver %S/transposed_weight_threads_driver.c --np 2 --config %configs/system_config_2_cpu.json
// RUN: %dhir_opt %s --dhir-bufferize -o %t.mlir
// RUN: %dhir_opt %t.mlir %configs/system_config_2_cpu.json --linalg-to-dhir --task-parallel-min-work=32768 --std-to-dhir --dhir-to-mpi | FileCheck %s
// CHECK-NOT:     memref<3x2xf32>
// CHECK:         omp.loop_nest {{.*}} collapse(3)
// CHECK-NEXT:    memref.alloca_scope
// CHECK-NEXT:    scf.for

#all = affine_map<(i, j, k, l) -> (i, j, k, l)>
#weight = affine_map<(i, j, k, l) -> (j, k)>

// out[i, j, k, l] = x[i, j, k, l] * w[k, j] + l
func.func @transposed_weight(%x: tensor<4x2x3x2048xf32>) -> tensor<4x2x3x2048xf32> {
  %w = arith.constant dense_resource<w> : tensor<3x2xf32>
  %e = tensor.empty() : tensor<2x3xf32>
  %t = linalg.transpose ins(%w : tensor<3x2xf32>) outs(%e : tensor<2x3xf32>) permutation = [1, 0]
  %init = tensor.empty() : tensor<4x2x3x2048xf32>
  %r = linalg.generic {indexing_maps = [#all, #weight, #all],
                       iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%x, %t : tensor<4x2x3x2048xf32>, tensor<2x3xf32>) outs(%init : tensor<4x2x3x2048xf32>) {
  ^bb0(%in: f32, %scale: f32, %o: f32):
    %l = linalg.index 3 : index
    %li = arith.index_cast %l : index to i32
    %lf = arith.sitofp %li : i32 to f32
    %m = arith.mulf %in, %scale : f32
    %s = arith.addf %m, %lf : f32
    linalg.yield %s : f32
  } -> tensor<4x2x3x2048xf32>
  return %r : tensor<4x2x3x2048xf32>
}

// 1 2 / 3 4 / 5 6
{-#
  dialect_resources: {
    builtin: {
      w: "0x040000000000803F0000004000004040000080400000A0400000C040"
    }
  }
#-}
