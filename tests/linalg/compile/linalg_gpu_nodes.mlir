// REQUIRES: tier0
// DHIR-CATEGORY: gpu-kernels
// A cluster config with GPU nodes is accepted on the linalg path, all-GPU or
// mixed, through the pass and both interfaces: the linalg op becomes tasks,
// and a task placed on a GPU node gets a GPU kernel. (Until the GPU path was
// checked on a GPU, these configs were refused unless allow-gpu-nodes was set.)
// Input with no linalg op that becomes a task (a fill, or a transpose of a
// constant global, which run on every rank) is left alone.

// RUN: %dhir_opt %s --split-input-file --dhir-attach-topology=config=%config_2_gpu --convert-linalg-to-dhir=min-work=0 | FileCheck %s
// RUN: %dhir_opt %s --split-input-file --dhir-attach-topology=config=%config_2_mixed --convert-linalg-to-dhir=min-work=0 | FileCheck %s
// RUN: %dhir_opt %s --split-input-file --dhir-attach-topology=config=%config_2_gpu --dhir-pipeline="linalg-to-dhir distribute-min-work=0" | FileCheck %s
// RUN: %dhir_opt %s --split-input-file %config_2_gpu --linalg-to-dhir --distribute-min-work=0 | FileCheck %s
// The whole pipeline: on the all-GPU config both halves of the add are
// kernels; on the mixed one, only the GPU node's half is.
// RUN: %dhir_opt %s --split-input-file %config_2_gpu --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=GPU2
// RUN: %dhir_opt %s --split-input-file %config_2_mixed --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=MIXED

// CHECK-LABEL: func.func @add(
// CHECK: "dhir.task"
// CHECK-LABEL: func.func @fill_only(
// CHECK-NOT: "dhir.task"
// CHECK-LABEL: func.func @const_transpose_only(
// CHECK-NOT: "dhir.task"

// GPU2-COUNT-2: gpu.launch_func
// GPU2-NOT: gpu.launch_func
// MIXED-COUNT-1: gpu.launch_func
// MIXED-NOT: gpu.launch_func

func.func @add(%a: memref<16x16xf32>, %b: memref<16x16xf32>, %o: memref<16x16xf32>) {
  %zero = arith.constant 0.0 : f32
  // A fill is not split into tasks (every rank runs it).
  linalg.fill ins(%zero : f32) outs(%o : memref<16x16xf32>)
  linalg.add ins(%a, %b : memref<16x16xf32>, memref<16x16xf32>) outs(%o : memref<16x16xf32>)
  return
}

// -----

// Nothing to convert.
func.func @fill_only(%o: memref<16x16xf32>) {
  %zero = arith.constant 0.0 : f32
  linalg.fill ins(%zero : f32) outs(%o : memref<16x16xf32>)
  return
}

// -----

// A transpose of a constant global into a buffer the function allocates is
// not turned into tasks either.
memref.global "private" constant @w : memref<2x3xf32> = dense<1.0>
func.func @const_transpose_only(%o: memref<3x2xf32>) {
  %w = memref.get_global @w : memref<2x3xf32>
  %t = memref.alloc() : memref<3x2xf32>
  linalg.transpose ins(%w : memref<2x3xf32>) outs(%t : memref<3x2xf32>) permutation = [1, 0]
  memref.copy %t, %o : memref<3x2xf32> to memref<3x2xf32>
  memref.dealloc %t : memref<3x2xf32>
  return
}
