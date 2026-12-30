// REQUIRES: tier0
// The distributed version survives a task checkpoint. Rank agreement must
// precede the branch, and worksharing only runs on its rank-local bodies.
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --affine-to-dhir --std-to-dhir --lower-replicate -o %t.tasks
// RUN: FileCheck %s --check-prefix=TASKS --input-file=%t.tasks --implicit-check-not=dhir.local_workshare
// RUN: %dhir_opt %t.tasks %configs/system_config_2_cpu.json --lower-converge --dhir-to-mpi --emit-mpi-init -o %t.resume
// RUN: %dhir_opt %s --dhir-attach-topology=config=%configs/system_config_2_cpu.json --dhir-pipeline="affine-to-dhir std-to-dhir lower-replicate lower-converge dhir-to-mpi emit-mpi-init" -o %t.once
// RUN: diff -u %t.once %t.resume
// RUN: FileCheck %s --input-file=%t.once
// RUN: %dhir_opt %t.tasks %configs/system_config_2_cpu.json --lower-converge --dhir-to-mpi --local-workshare=false | FileCheck %s --check-prefix=OFF --implicit-check-not=dhir.local_workshare
// TASKS: "dhir.if_disjoint"
// TASKS-COUNT-2: "dhir.task"
// CHECK: mpi.init
// CHECK: mpi.allreduce({{.*}}MPI_MIN
// CHECK: scf.if
// CHECK-COUNT-2: dhir.local_workshare_general_guard
// CHECK-NOT: dhir.local_workshare_general_guard
// CHECK: } else {
// CHECK-NOT: omp.parallel
// CHECK: mpi.barrier
// OFF: mpi.allreduce
// OFF: omp.parallel
func.func @copy(%a: memref<16x4096xf32>, %b: memref<16x4096xf32>) {
  affine.for %i = 0 to 16 {
    affine.for %j = 0 to 4096 {
      %x = affine.load %a[%i, %j] : memref<16x4096xf32>
      affine.store %x, %b[%i, %j] : memref<16x4096xf32>
    }
  }
  return
}
