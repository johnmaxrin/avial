// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// A threshold below 0 is an error. Before, it had the effect of 0, the opposite of a large one.
// RUN: not %dhir_opt %s %config_4_cpu --linalg-to-dhir --distribute-min-work=-5 2>&1 | FileCheck %s --check-prefix=DISTRIBUTE
// RUN: not %dhir_opt %s --pass-pipeline="builtin.module(dhir-attach-topology{config=%config_4_cpu},dhir-pipeline{linalg-to-dhir distribute-min-work=-5})" 2>&1 | FileCheck %s --check-prefix=DISTRIBUTE
// RUN: not %dhir_opt %s %config_4_cpu --linalg-to-dhir --task-parallel-min-work=-1 2>&1 | FileCheck %s --check-prefix=THREADS
// RUN: not %dhir_opt %s %config_4_cpu --std-to-dhir --lower-replicate --task-parallel-min-work=-1 2>&1 | FileCheck %s --check-prefix=THREADS
// The largest value is fine: nothing is split, and no loop gets threads.
// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --distribute-min-work=9223372036854775807 --task-parallel-min-work=9223372036854775807 | FileCheck %s

// DISTRIBUTE: error: convert-linalg-to-dhir: min-work (distribute-min-work of the pipeline) must not be negative, but is -5
// THREADS: error: dhir-parallelize-tasks: min-work (task-parallel-min-work of the pipeline) must not be negative, but is -1

// CHECK-NOT: scf.parallel
// CHECK:     partitioned = false
// CHECK-NOT: {{scf.parallel|"dhir.task"}}
func.func @add(%a: memref<512x512xf32>, %b: memref<512x512xf32>) {
  linalg.add ins(%a, %a : memref<512x512xf32>, memref<512x512xf32>) outs(%b : memref<512x512xf32>)
  return
}
