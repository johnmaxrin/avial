// REQUIRES: tier0
// DHIR-CATEGORY: parallel-outer + reduction-inner
// dhir-parallelize-tasks lowers the linalg ops inside dhir.tasks to
// scf.parallel over their parallel iterators, with scf.for for the reduction
// iterators inside, so each rank runs its rows on several OpenMP threads.
// Linalg ops outside tasks (pure initializers) are left to linalg-to-loops,
// which makes scf.for. The nests here are tiny, so min-work=0 asks for threads
// whatever the size (task_parallel_min_work.mlir tests the threshold).

// The pass on its own.
// RUN: %dhir_opt %s --dhir-attach-topology=config=%config_4_cpu --convert-linalg-to-dhir=min-work=0 --dhir-parallelize-tasks=min-work=0 | FileCheck %s --check-prefix=PASS

// Through dhir-to-mpi: an OpenMP loop inside the task's rank guard.
// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --distribute-min-work=0 --task-parallel-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=MPI

// task-parallel-loops=false (and --task-parallel-loops=false) give the old
// output: linalg-to-loops for every op, so no OpenMP.
// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi --task-parallel-loops=false -o %t.off.mlir
// RUN: %dhir_opt %s --dhir-attach-topology=config=%config_4_cpu --convert-linalg-to-dhir=min-work=0 --convert-linalg-to-loops --convert-std-to-dhir --dhir-pipeline=dhir-to-mpi -o %t.old.mlir
// RUN: diff %t.off.mlir %t.old.mlir
// RUN: %dhir_opt %s --dhir-attach-topology=config=%config_4_cpu --dhir-pipeline="linalg-to-dhir distribute-min-work=0 std-to-dhir dhir-to-mpi task-parallel-loops=false" -o %t.off2.mlir
// RUN: diff %t.off.mlir %t.off2.mlir
// RUN: FileCheck %s --check-prefix=OFF --input-file=%t.off.mlir

// PASS-LABEL: func.func @mm
// PASS: "dhir.if_disjoint"
// The fill initializes C on every rank, outside the tasks.
// PASS: linalg.fill
// PASS: "dhir.task"
// PASS-NOT: linalg.matmul
// PASS: scf.parallel (%[[I:.*]], %[[J:.*]]) = (%{{.*}}, %{{.*}}) to (%{{.*}}, %{{.*}}) step
// PASS-NEXT: scf.for %[[K:.*]] = %{{.*}} to %{{.*}} step
// PASS: arith.mulf
// PASS: arith.addf
// PASS: "dhir.yield"
// PASS-NOT: linalg.matmul
// PASS: }, {
// PASS: linalg.fill
// PASS-NEXT: linalg.matmul
// PASS-NOT: "dhir.task"

// A reduction between two parallel iterators: only the outermost loop is
// parallel; the inner parallel iterator becomes an scf.for, so there are no
// nested OpenMP teams.
// PASS-LABEL: func.func @reduce_middle
// PASS: "dhir.task"
// PASS: scf.parallel (%{{.*}}) = (%{{.*}}) to (%{{.*}}) step
// PASS-NOT: scf.parallel
// PASS: scf.for
// PASS-NOT: scf.parallel
// PASS: scf.for
// PASS-NOT: scf.parallel
// PASS: "dhir.yield"

// A reduction outside the parallel iterator: the scf.parallel is inside the
// scf.for, so each iteration of the reduction starts its own OpenMP team.
// PASS-LABEL: func.func @reduce_outer
// PASS: "dhir.task"
// PASS-NOT: scf.parallel
// PASS: scf.for
// PASS: scf.parallel
// PASS: "dhir.yield"

// MPI-LABEL: func.func @mm
// MPI-NOT: linalg.
// The fill: sequential loops outside the guards, on every rank.
// MPI: scf.for
// MPI: scf.for
// MPI: call @dhir_comm_bcast(
// MPI: scf.if
// MPI-NOT: }
// MPI: omp.parallel
// MPI-NEXT: omp.wsloop
// MPI-NEXT: omp.loop_nest (%{{.*}}, %{{.*}}) : index = {{.*}} collapse(2)
// MPI: scf.for
// MPI: arith.mulf
// MPI: mpi.barrier

// MPI-LABEL: func.func @reduce_middle
// MPI: %[[RANK:.*]] = arith.cmpi eq, %{{.*}}, %{{.*}} : i32
// MPI-NEXT: scf.if %[[RANK]]
// MPI-NOT: }
// MPI: omp.parallel
// MPI-NEXT: omp.wsloop
// MPI-NEXT: omp.loop_nest (%{{[^,]*}}) : index =
// MPI-NOT: omp.parallel
// MPI: omp.terminator

// MPI-LABEL: func.func @reduce_outer
// MPI: %[[RANK:.*]] = arith.cmpi eq, %{{.*}}, %{{.*}} : i32
// MPI-NEXT: scf.if %[[RANK]]
// MPI-NOT: }
// MPI: scf.for
// MPI-NOT: }
// MPI: omp.parallel
// MPI-NEXT: omp.wsloop

// OFF-NOT: omp.
// OFF-LABEL: func.func @mm
// OFF: call @dhir_comm_bcast(
// OFF: %[[RANK:.*]] = arith.cmpi eq, %{{.*}}, %{{.*}} : i32
// OFF-NEXT: scf.if %[[RANK]]
// OFF-NEXT: scf.for
// OFF-NOT: omp.

func.func @mm(%a: memref<8x4xf32> {dhir.replicated}, %b: memref<4x6xf32> {dhir.replicated}, %c: memref<8x6xf32>) {
  %zero = arith.constant 0.0 : f32
  linalg.fill ins(%zero : f32) outs(%c : memref<8x6xf32>)
  linalg.matmul ins(%a, %b : memref<8x4xf32>, memref<4x6xf32>) outs(%c : memref<8x6xf32>)
  return
}

// out[i, k] = sum_j in[i, j, k]
func.func @reduce_middle(%in: memref<8x3x5xf32> {dhir.replicated}, %out: memref<8x5xf32> {dhir.replicated}) {
  linalg.generic {indexing_maps = [affine_map<(i, j, k) -> (i, j, k)>, affine_map<(i, j, k) -> (i, k)>],
                  iterator_types = ["parallel", "reduction", "parallel"]}
      ins(%in : memref<8x3x5xf32>) outs(%out : memref<8x5xf32>) {
  ^bb0(%x: f32, %acc: f32):
    %s = arith.addf %x, %acc : f32
    linalg.yield %s : f32
  }
  return
}

// out[j] = sum_i in[i, j]
func.func @reduce_outer(%in: memref<8x5xf32> {dhir.replicated}, %out: memref<5xf32> {dhir.replicated}) {
  linalg.generic {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (j)>],
                  iterator_types = ["reduction", "parallel"]}
      ins(%in : memref<8x5xf32>) outs(%out : memref<5xf32>) {
  ^bb0(%x: f32, %acc: f32):
    %s = arith.addf %x, %acc : f32
    linalg.yield %s : f32
  }
  return
}
