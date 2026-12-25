// REQUIRES: tier0
// DHIR-CATEGORY: gpu-target
// Colab's Tesla T4 (system_config_1_t4.json, sm_75) whatever DHIR_GPU_ARCH is.
// The default PTX needs no toolkit; a cubin or a fat binary needs a ptxas that
// has sm_75 (CUDA 10 or newer), and math needs libdevice.

// RUN: rm -rf %t && mkdir -p %t
// RUN: %dhir_opt %s %config_1_t4 --mpi-impl=mpich --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi --lower-to-llvm -o %t/isa.mlir
// RUN: %python %S/Inputs/extract_ptx.py %t/isa.mlir add_kernel | FileCheck %s --check-prefix=PTX
// PTX: .target sm_75
// PTX: .visible .entry add_kernel(

// RUN: %if ptxas-sm_75 %{ %python %S/Inputs/extract_ptx.py %t/isa.mlir add_kernel > %t/add.ptx %}
// RUN: %if ptxas-sm_75 %{ %ptxas -arch=sm_75 %t/add.ptx -o %t/add.cubin %}
// RUN: %if ptxas-sm_75 && fatbinary %{ %dhir_opt %s %config_1_t4 --mpi-impl=mpich --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi --lower-to-llvm --gpu-binary-format=fatbin | FileCheck %s --check-prefix=FATBIN %}
// sm_75 is MLIR's default chip, so the target prints without it.
// FATBIN: gpu.binary @add_kernel  [#gpu.object<#nvvm.target, {{.*}}"P\EDU\BA

// RUN: %if libdevice %{ %dhir_opt %S/gpu_math_libdevice.mlir %config_1_t4 --mpi-impl=mpich --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi --lower-to-llvm -o %t/math.mlir %}
// RUN: %if libdevice %{ %python %S/Inputs/extract_ptx.py %t/math.mlir act_kernel | FileCheck %s --check-prefix=MATH %}
// RUN: %if ptxas-sm_75 && libdevice %{ %python %S/Inputs/extract_ptx.py %t/math.mlir act_kernel > %t/math.ptx %}
// RUN: %if ptxas-sm_75 && libdevice %{ %ptxas -arch=sm_75 %t/math.ptx -o %t/math.cubin %}
// MATH: .target sm_75
// MATH-NOT: __nv_

func.func @add(%a: memref<16x16xf32>, %b: memref<16x16xf32>, %o: memref<16x16xf32>) {
  linalg.add ins(%a, %b : memref<16x16xf32>, memref<16x16xf32>) outs(%o : memref<16x16xf32>)
  return
}
