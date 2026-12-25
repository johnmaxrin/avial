// REQUIRES: tier0
// DHIR-CATEGORY: math-lowering
// Device code has no libm to call.

// RUN: not %dhir_opt %s --dhir-lower-math-to-libm 2>&1 | FileCheck %s

// CHECK: error: cannot lower 'math.erf' in a gpu.module: device code has no libm

module attributes {gpu.container_module} {
  gpu.module @kernels {
    func.func @f(%x: f32) -> f32 {
      %0 = math.erf %x : f32
      return %0 : f32
    }
  }
}
