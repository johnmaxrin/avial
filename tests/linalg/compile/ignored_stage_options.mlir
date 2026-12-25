// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// An option that only a stage reads, given without that stage, changes nothing:
// say so, in both interfaces, rather than ignore it silently. --skip-mpi-init
// asks for the default, which holds without --dhir-to-mpi too.
// RUN: %dhir_opt %s %config_4_cpu --task-parallel-loops=false --task-parallel-min-work=1 --distribute-min-work=1 --emit-mpi-init --gpu-binary-format=fatbin -o /dev/null 2>&1 | FileCheck %s
// RUN: %dhir_opt %s --pass-pipeline="builtin.module(dhir-attach-topology{config=%config_4_cpu},dhir-pipeline{std-to-dhir task-parallel-loops=false task-parallel-min-work=1 distribute-min-work=1 emit-mpi-init gpu-binary-format=fatbin})" -o /dev/null 2>&1 | FileCheck %s
// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --task-parallel-loops=false --task-parallel-min-work=1 -o /dev/null 2>&1 | FileCheck %s --check-prefix=SEQ
// An option given with its default value is given all the same, so it is
// mentioned too.
// RUN: %dhir_opt %s %config_4_cpu --std-to-dhir --emit-mpi-init=false -o /dev/null 2>&1 | FileCheck %s --check-prefix=INIT
// RUN: %dhir_opt %s --pass-pipeline="builtin.module(dhir-attach-topology{config=%config_4_cpu},dhir-pipeline{std-to-dhir emit-mpi-init=false})" -o /dev/null 2>&1 | FileCheck %s --check-prefix=INIT
// With their stages, or not given, they are not mentioned.
// RUN: %dhir_opt %s %config_4_cpu --mpi-impl=mpich --linalg-to-dhir --task-parallel-loops=false --std-to-dhir --dhir-to-mpi --emit-mpi-init --lower-to-llvm --gpu-binary-format=isa -o /dev/null 2>&1 | FileCheck %s --check-prefix=QUIET --allow-empty
// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --task-parallel-min-work=1 --distribute-min-work=1 -o /dev/null 2>&1 | FileCheck %s --check-prefix=QUIET --allow-empty
// RUN: %dhir_opt %s %config_4_cpu --std-to-dhir --lower-replicate --task-parallel-loops=false --task-parallel-min-work=1 -o /dev/null 2>&1 | FileCheck %s --check-prefix=SEQ
// RUN: %dhir_opt %s %config_4_cpu --std-to-dhir --lower-replicate --task-parallel-loops=false -o /dev/null 2>&1 | FileCheck %s --check-prefix=QUIET --allow-empty
// RUN: %dhir_opt %s %config_4_cpu --std-to-dhir --lower-replicate --task-parallel-min-work=1 -o /dev/null 2>&1 | FileCheck %s --check-prefix=QUIET --allow-empty
// RUN: %dhir_opt %s %config_4_cpu --skip-mpi-init --std-to-dhir -o /dev/null 2>&1 | FileCheck %s --check-prefix=QUIET --allow-empty
// RUN: %dhir_opt %s --pass-pipeline="builtin.module(dhir-attach-topology{config=%config_4_cpu},dhir-pipeline{std-to-dhir})" -o /dev/null 2>&1 | FileCheck %s --check-prefix=QUIET --allow-empty

// CHECK: warning: task-parallel-loops has no effect without linalg-to-dhir or lower-replicate
// CHECK-NEXT: warning: task-parallel-min-work has no effect without linalg-to-dhir or lower-replicate
// CHECK-NEXT: warning: distribute-min-work has no effect without linalg-to-dhir
// CHECK-NEXT: warning: emit-mpi-init has no effect without dhir-to-mpi
// CHECK-NEXT: warning: gpu-binary-format has no effect without lower-to-llvm
// CHECK-NOT: warning

// INIT-NOT: warning
// INIT: warning: emit-mpi-init has no effect without dhir-to-mpi
// INIT-NOT: warning

// SEQ: warning: task-parallel-min-work has no effect without task-parallel-loops
// SEQ-NOT: warning

// QUIET-NOT: warning

func.func @add(%a: memref<4xf32>, %b: memref<4xf32>) {
  linalg.add ins(%a, %a : memref<4xf32>, memref<4xf32>) outs(%b : memref<4xf32>)
  return
}
