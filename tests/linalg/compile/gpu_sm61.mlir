// REQUIRES: tier0
// DHIR-CATEGORY: gpu-target
// The cluster's Pascal GPUs (sm_61) stay a target whatever DHIR_GPU_ARCH is.
// The default PTX needs no toolkit, and is PTX 6.0 or older, which CUDA 9.0
// reads. A cubin or a fat binary needs a ptxas that has sm_61 (CUDA 9 to 12:
// CUDA 13 dropped sm_50 to sm_72), and math needs libdevice.

// RUN: rm -rf %t && mkdir -p %t
// RUN: sed 's/"sm_[0-9]*"/"sm_61"/' %config_1_gpu > %t/sm61.json
// RUN: %dhir_opt %s %t/sm61.json --mpi-impl=mpich --linalg-to-dhir --std-to-dhir --dhir-to-mpi --lower-to-llvm -o %t/isa.mlir
// RUN: %python %S/Inputs/extract_ptx.py %t/isa.mlir add_kernel | FileCheck %s --check-prefix=PTX
// PTX: .version {{[1-5]\.[0-9]|6\.0}}{{$}}
// PTX: .target sm_61
// PTX: .visible .entry add_kernel(

// RUN: %if ptxas-sm_61 %{ %python %S/Inputs/extract_ptx.py %t/isa.mlir add_kernel > %t/add.ptx %}
// RUN: %if ptxas-sm_61 %{ %ptxas -arch=sm_61 %t/add.ptx -o %t/add.cubin %}
// RUN: %if ptxas-sm_61 && fatbinary %{ %dhir_opt %s %t/sm61.json --mpi-impl=mpich --linalg-to-dhir --std-to-dhir --dhir-to-mpi --lower-to-llvm --gpu-binary-format=fatbin | FileCheck %s --check-prefix=FATBIN %}
// FATBIN: gpu.binary @add_kernel  [#gpu.object<#nvvm.target<{{.*}}chip = "sm_61"{{.*}}>, {{.*}}"P\EDU\BA

// Math links libdevice for sm_61 too.
// RUN: %if libdevice %{ %dhir_opt %S/gpu_math_libdevice.mlir %t/sm61.json --mpi-impl=mpich --linalg-to-dhir --std-to-dhir --dhir-to-mpi --lower-to-llvm -o %t/math.mlir %}
// RUN: %if libdevice %{ %python %S/Inputs/extract_ptx.py %t/math.mlir act_kernel | FileCheck %s --check-prefix=MATH %}
// RUN: %if ptxas-sm_61 && libdevice %{ %python %S/Inputs/extract_ptx.py %t/math.mlir act_kernel > %t/math.ptx %}
// RUN: %if ptxas-sm_61 && libdevice %{ %ptxas -arch=sm_61 %t/math.ptx -o %t/math.cubin %}
// MATH: .target sm_61
// MATH-NOT: __nv_

func.func @add(%a: memref<16x16xf32>, %b: memref<16x16xf32>, %o: memref<16x16xf32>) {
  linalg.add ins(%a, %b : memref<16x16xf32>, memref<16x16xf32>) outs(%o : memref<16x16xf32>)
  return
}
