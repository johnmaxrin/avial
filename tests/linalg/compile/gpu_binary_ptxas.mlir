// REQUIRES: tier0, ptxas, fatbinary
// DHIR-CATEGORY: gpu-target
// With a CUDA toolkit (DHIR_CUDA_PATH, or ptxas on PATH), ptxas assembles the
// kernel's PTX for the config's architecture: gpu-binary-format=bin embeds an
// cubin (sm_61, or DHIR_GPU_ARCH), fatbin a fat binary (also needs fatbinary).

// RUN: %dhir_opt %s %config_1_gpu --mpi-impl=mpich --linalg-to-dhir --std-to-dhir --dhir-to-mpi --lower-to-llvm --gpu-binary-format=bin | FileCheck %s --check-prefix=BIN
// BIN: gpu.binary @add_kernel  [#gpu.object<#nvvm.target{{(<[^>]*>)?}}, {{.*}}bin = "\7FELF

// RUN: %dhir_opt %s %config_1_gpu --mpi-impl=mpich --linalg-to-dhir --std-to-dhir --dhir-to-mpi --lower-to-llvm --gpu-binary-format=fatbin | FileCheck %s --check-prefix=FATBIN
// A fat binary starts with the magic number 0xBA55ED50, little-endian.
// FATBIN: gpu.binary @add_kernel  [#gpu.object<#nvvm.target{{(<[^>]*>)?}}, {{.*}}, "P\EDU\BA

// The PTX of the default format assembles for that architecture.
// RUN: %dhir_opt %s %config_1_gpu --mpi-impl=mpich --linalg-to-dhir --std-to-dhir --dhir-to-mpi --lower-to-llvm -o %t.mlir
// RUN: %python %S/Inputs/extract_ptx.py %t.mlir add_kernel > %t.ptx
// RUN: %ptxas -arch=%gpu_arch %t.ptx -o %t.cubin

func.func @add(%a: memref<16x16xf32>, %b: memref<16x16xf32>, %o: memref<16x16xf32>) {
  linalg.add ins(%a, %b : memref<16x16xf32>, memref<16x16xf32>) outs(%o : memref<16x16xf32>)
  return
}
