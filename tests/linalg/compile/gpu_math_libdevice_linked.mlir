// REQUIRES: tier0, libdevice
// DHIR-CATEGORY: gpu-kernels
// With a CUDA toolkit (DHIR_CUDA_PATH), libdevice is linked into the kernel:
// its PTX calls no __nv_ function, and ptxas (if there is one) assembles it.

// RUN: %dhir_opt %S/gpu_math_libdevice.mlir %config_1_gpu --linalg-to-dhir --allow-gpu-nodes --std-to-dhir --dhir-to-mpi --lower-to-llvm -o %t.mlir
// RUN: %python %S/Inputs/extract_ptx.py %t.mlir act_kernel | FileCheck %s
// CHECK: .visible .entry act_kernel(
// CHECK-NOT: __nv_
// CHECK: ex2.approx
// CHECK-NOT: __nv_
