// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// The DHIR passes are anchored on builtin.module; nesting them under func.func
// is rejected by the pass manager.

// RUN: not %dhir_opt %s --pass-pipeline="builtin.module(func.func(convert-affine-to-dhir))" 2>&1 | FileCheck %s
// RUN: not %dhir_opt %s --pass-pipeline="builtin.module(func.func(convert-linalg-to-dhir))" 2>&1 | FileCheck %s
// RUN: not %dhir_opt %s --pass-pipeline="builtin.module(func.func(convert-std-to-dhir))" 2>&1 | FileCheck %s
// RUN: not %dhir_opt %s --pass-pipeline="builtin.module(func.func(dhir-parallelize-tasks))" 2>&1 | FileCheck %s
// RUN: not %dhir_opt %s --pass-pipeline="builtin.module(func.func(dhir-lower-replicate))" 2>&1 | FileCheck %s
// RUN: not %dhir_opt %s --pass-pipeline="builtin.module(func.func(dhir-lower-converge))" 2>&1 | FileCheck %s
// RUN: not %dhir_opt %s --pass-pipeline="builtin.module(func.func(convert-dhir-to-mpi))" 2>&1 | FileCheck %s
// RUN: not %dhir_opt %s --pass-pipeline="builtin.module(func.func(dhir-attach-topology))" 2>&1 | FileCheck %s
// RUN: not %dhir_opt %s --pass-pipeline="builtin.module(func.func(dhir-strip-mpi-dlti))" 2>&1 | FileCheck %s
// RUN: not %dhir_opt %s --pass-pipeline="builtin.module(func.func(dhir-lower-math-to-libm))" 2>&1 | FileCheck %s
// RUN: not %dhir_opt %s --pass-pipeline="builtin.module(func.func(dhir-wrap-asserts))" 2>&1 | FileCheck %s
// RUN: not %dhir_opt %s --pass-pipeline="builtin.module(func.func(dhir-map-gpu-tasks))" 2>&1 | FileCheck %s
// RUN: not %dhir_opt %s --pass-pipeline="builtin.module(func.func(dhir-convert-mpi-to-llvm))" 2>&1 | FileCheck %s
// RUN: not %dhir_opt %s --pass-pipeline="builtin.module(func.func(dhir-deallocate-buffers))" 2>&1 | FileCheck %s

// CHECK: restricted to 'builtin.module' on a PassManager intended to run on 'func.func'

func.func @f() {
  return
}
