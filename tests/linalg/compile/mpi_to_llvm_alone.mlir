// REQUIRES: tier0
// DHIR-CATEGORY: llvm-lowering
// dhir-convert-mpi-to-llvm creates LLVM dialect ops, so it declares the LLVM
// dialect as a dependent dialect: run alone on a module that does not use the
// LLVM dialect yet, it must not have to load it while the pass manager runs.
// An assertions-enabled MLIR aborts with "Loading a dialect (llvm) while in a
// multi-threaded execution context" otherwise; a release build only shows it
// as an unsynchronized change to the context, so this test can fail only on an
// assertions build.
// RUN: %dhir_opt %s --dhir-convert-mpi-to-llvm | FileCheck %s

// CHECK-LABEL: func.func @f(
// CHECK: return
func.func @f() {
  return
}
