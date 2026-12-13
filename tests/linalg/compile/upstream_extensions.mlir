// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// convert-to-llvm lowers the same dialects as it does in mlir-opt, except mpi,
// whose ConvertToLLVM interface is left out (see libs/registration.cc).

// RUN: %dhir_opt %s --convert-to-llvm | FileCheck %s
// RUN: %dhir_opt %s --pass-pipeline="builtin.module(gpu.module(convert-to-llvm{dynamic=true}))" | FileCheck %s --check-prefix=GPU

// CHECK-NOT: complex.add
// CHECK-NOT: index.add
// CHECK: mpi.comm_world
// GPU: llvm.func @kernel()
module attributes {gpu.container_module} {
  func.func @other_dialects(%a: complex<f32>, %i: index) -> (complex<f32>, index) {
    %0 = complex.add %a, %a : complex<f32>
    %1 = index.add %i, %i
    return %0, %1 : complex<f32>, index
  }

  func.func @mpi() -> !mpi.comm {
    %0 = mpi.comm_world : !mpi.comm
    return %0 : !mpi.comm
  }

  gpu.module @kernels [#nvvm.target] {
    gpu.func @kernel() kernel {
      gpu.return
    }
  }
}
