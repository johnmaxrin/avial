// REQUIRES: tier0
// DHIR-CATEGORY: negative-check
// The linalg path lowers task bodies to host loops, so a cluster with any GPU
// node is refused rather than compiled into host code that reads device
// memory: on an all-GPU and on a mixed config (whichever node the op would go
// to), through the pass and the original interface. Input with no linalg op
// to convert, and the experimental allow-gpu-nodes opt-in, are not refused.

// RUN: %dhir_opt %s --split-input-file --dhir-attach-topology=config=%config_2_gpu --convert-linalg-to-dhir --verify-diagnostics
// RUN: %dhir_opt %s --split-input-file --dhir-attach-topology=config=%config_2_mixed --convert-linalg-to-dhir --verify-diagnostics
// RUN: not %dhir_opt %s %config_2_gpu --linalg-to-dhir --std-to-dhir --dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=ERR
// RUN: not %dhir_opt %s %config_2_mixed --linalg-to-dhir --std-to-dhir --dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=ERR
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%config_2_gpu --dhir-pipeline="linalg-to-dhir std-to-dhir dhir-to-mpi" 2>&1 | FileCheck %s --check-prefix=ERR

// RUN: %dhir_opt %s --split-input-file --dhir-attach-topology=config=%config_2_gpu --convert-linalg-to-dhir=allow-gpu-nodes | FileCheck %s --check-prefix=ALLOWED
// RUN: %dhir_opt %s --split-input-file --dhir-attach-topology=config=%config_2_gpu --dhir-pipeline="linalg-to-dhir allow-gpu-nodes" | FileCheck %s --check-prefix=ALLOWED
// RUN: %dhir_opt %s %config_2_gpu --linalg-to-dhir --allow-gpu-nodes | FileCheck %s --check-prefix=ALLOWED

// ERR: error: GPU nodes are not supported on the linalg path yet
// ALLOWED: "dhir.task"

func.func @add(%a: memref<16x16xf32>, %b: memref<16x16xf32>, %o: memref<16x16xf32>) {
  %zero = arith.constant 0.0 : f32
  // A fill is not split into tasks (every rank runs it), so the error is at
  // the first op that is.
  linalg.fill ins(%zero : f32) outs(%o : memref<16x16xf32>)
  // expected-error @below {{GPU nodes are not supported on the linalg path yet: task bodies are lowered to host loops; use a CPU-only cluster config}}
  linalg.add ins(%a, %b : memref<16x16xf32>, memref<16x16xf32>) outs(%o : memref<16x16xf32>)
  return
}

// -----

// Nothing to convert.
func.func @fill_only(%o: memref<16x16xf32>) {
  %zero = arith.constant 0.0 : f32
  linalg.fill ins(%zero : f32) outs(%o : memref<16x16xf32>)
  return
}
