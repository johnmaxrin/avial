// REQUIRES: tier0
// DHIR-CATEGORY: gpu-target
// A GPU task's kernel is compiled for the config's GPU architecture (sm_61, or DHIR_GPU_ARCH)
// and embedded as PTX by default (gpu-binary-format=isa): the CUDA driver
// compiles PTX when the program loads it, so building needs no CUDA toolkit.
// bin and fatbin assemble it at compile time with ptxas.

// RUN: %dhir_opt %s %config_1_gpu --mpi-impl=mpich --linalg-to-dhir --std-to-dhir --dhir-to-mpi --lower-to-llvm | FileCheck %s -DARCH=%gpu_arch
// RUN: %dhir_opt %s %config_1_gpu --mpi-impl=mpich --linalg-to-dhir --std-to-dhir --dhir-to-mpi --lower-to-llvm --gpu-binary-format=isa | FileCheck %s -DARCH=%gpu_arch
// RUN: %dhir_opt %s --pass-pipeline="builtin.module(dhir-attach-topology{config=%config_1_gpu mpi-impl=mpich}, dhir-pipeline{linalg-to-dhir std-to-dhir dhir-to-mpi lower-to-llvm gpu-binary-format=isa})" | FileCheck %s -DARCH=%gpu_arch
// CHECK: gpu.binary @add_kernel  [#gpu.object<#nvvm.target{{(<[^>]*>)?}}, {{.*}}assembly = "{{.*}}.target [[ARCH]]{{.*}}.visible .entry add_kernel(

// The option is passed on to gpu-module-to-binary.
// RUN: %dhir_opt %s %config_1_gpu --lower-to-llvm --gpu-binary-format=fatbin --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=FATBIN
// RUN: %dhir_opt %s --pass-pipeline="builtin.module(dhir-lower-to-llvm{gpu-binary-format=bin})" --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=BIN
// FATBIN: gpu-module-to-binary{format=fatbin
// BIN: gpu-module-to-binary{format=bin

// RUN: not %dhir_opt %s %config_1_gpu --lower-to-llvm --gpu-binary-format=cubin 2>&1 | FileCheck %s --check-prefix=BAD
// BAD: Cannot find option named 'cubin'!

func.func @add(%a: memref<16x16xf32>, %b: memref<16x16xf32>, %o: memref<16x16xf32>) {
  linalg.add ins(%a, %b : memref<16x16xf32>, memref<16x16xf32>) outs(%o : memref<16x16xf32>)
  return
}
