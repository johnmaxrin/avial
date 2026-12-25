// REQUIRES: tier0
// DHIR-CATEGORY: gpu-kernels
// Math functions in a GPU task (softmax's exp, GELU's erf, a norm's rsqrt)
// become calls to CUDA's libdevice (__nv_expf, ...), which gpu-module-to-binary
// links from the CUDA toolkit (CUDA_ROOT, CUDA_HOME or CUDA_PATH; see
// NVVM::getCUDAToolkitPath). dhir-check-libdevice makes a missing libdevice a
// compile-time error: the PTX would otherwise leave them undefined, and the
// program would fail when the CUDA driver loads it.

// RUN: rm -rf %t && mkdir -p %t/nocuda
// RUN: env -u CUDA_ROOT -u CUDA_PATH CUDA_HOME=%t/nocuda not %dhir_opt %s %config_1_gpu --mpi-impl=mpich --linalg-to-dhir --std-to-dhir --dhir-to-mpi --lower-to-llvm -o /dev/null 2>&1 | FileCheck %s --check-prefix=MISSING
// MISSING: error: the GPU kernels in 'act_kernel' call libdevice math functions (__nv_erff, __nv_expf, __nv_rsqrtf), but there is no {{.*}}nocuda/nvvm/libdevice/libdevice.10.bc in the CUDA toolkit CUDA_HOME names (CUDA_ROOT, CUDA_HOME and CUDA_PATH are read in that order): set CUDA_HOME to a CUDA toolkit

// The error names the variable in effect: CUDA_ROOT comes before a CUDA_HOME
// that has libdevice. A variable set to an empty string is still in effect.
// RUN: mkdir -p %t/good/nvvm/libdevice && touch %t/good/nvvm/libdevice/libdevice.10.bc
// RUN: env -u CUDA_PATH CUDA_ROOT=%t/missing CUDA_HOME=%t/good not %dhir_opt %s %config_1_gpu --mpi-impl=mpich --linalg-to-dhir --std-to-dhir --dhir-to-mpi --lower-to-llvm -o /dev/null 2>&1 | FileCheck %s --check-prefix=ROOT
// ROOT: but there is no {{.*}}missing/nvvm/libdevice/libdevice.10.bc in the CUDA toolkit CUDA_ROOT names (CUDA_ROOT, CUDA_HOME and CUDA_PATH are read in that order): set CUDA_ROOT to a CUDA toolkit
// RUN: env -u CUDA_PATH CUDA_ROOT= CUDA_HOME=%t/good not %dhir_opt %s %config_1_gpu --mpi-impl=mpich --linalg-to-dhir --std-to-dhir --dhir-to-mpi --lower-to-llvm -o /dev/null 2>&1 | FileCheck %s --check-prefix=EMPTY
// EMPTY: but CUDA_ROOT is set and empty, which makes gpu-module-to-binary look for nvvm/libdevice/libdevice.10.bc in the working directory, and there is none: unset CUDA_ROOT or set it to a CUDA toolkit

// A GPU task without math functions needs no toolkit.
// RUN: env -u CUDA_ROOT -u CUDA_PATH CUDA_HOME=%t/nocuda %dhir_opt %S/gpu_binary_format.mlir %config_1_gpu --mpi-impl=mpich --linalg-to-dhir --std-to-dhir --dhir-to-mpi --lower-to-llvm -o /dev/null

#id = affine_map<(d0) -> (d0)>
func.func @act(%a: memref<64xf32>, %o: memref<64xf32>) {
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%a : memref<64xf32>) outs(%o : memref<64xf32>) {
  ^bb0(%x: f32, %y: f32):
    %e = math.exp %x : f32
    %r = math.erf %e : f32
    %q = math.rsqrt %r : f32
    linalg.yield %q : f32
  }
  return
}
