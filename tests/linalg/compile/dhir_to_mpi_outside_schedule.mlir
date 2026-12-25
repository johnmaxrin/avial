// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// convert-dhir-to-mpi lowers dhir.schedule only, so DHIR ops outside one (as
// when std-to-dhir is left out) are an error instead of being left behind.

// RUN: not %dhir_opt %s --dhir-attach-topology=config=%config_4_cpu --dhir-pipeline="linalg-to-dhir dhir-to-mpi lower-to-llvm" 2>&1 | FileCheck %s --implicit-check-not="error:"
// RUN: not %dhir_opt %s %config_4_cpu --linalg-to-dhir --dhir-to-mpi --lower-to-llvm 2>&1 | FileCheck %s --implicit-check-not="error:"

// CHECK: error: 'dhir.task' is not in a dhir.schedule, which is all convert-dhir-to-mpi lowers (run convert-std-to-dhir first)

func.func @f(%a: memref<8xf32>, %b: memref<8xf32>) {
  linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%b : memref<8xf32>)
  return
}
