// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// The lower-converge stage, through the original interface and through
// dhir-pipeline.

// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir --std-to-dhir --lower-replicate -o %t.kept.mlir
// RUN: FileCheck %s --check-prefix=KEPT --input-file=%t.kept.mlir

// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge -o %t.inlined.mlir
// RUN: %dhir_opt %s --dhir-attach-topology=config=%config_4_cpu --dhir-pipeline="affine-to-dhir std-to-dhir lower-replicate lower-converge" -o %t.inlined.pipeline.mlir
// RUN: diff %t.inlined.mlir %t.inlined.pipeline.mlir
// RUN: FileCheck %s --check-prefix=INLINED --input-file=%t.inlined.mlir

// RUN: sed 's/repId = 1 : i64/repId = 19 : i64/g' %t.kept.mlir > %t.renumbered
// RUN: %dhir_opt %t.renumbered %config_4_cpu --lower-converge -o %t.resumed
// RUN: %dhir_opt %t.resumed --canonicalize | FileCheck %s --check-prefix=EXIT --implicit-check-not='needBroadcast = true'
// RUN: %dhir_opt %t.resumed %config_4_cpu --dhir-to-mpi | FileCheck %s --check-prefix=MPI --implicit-check-not='"dhir.observe"'

// KEPT: "dhir.converge"(%arg0)
// KEPT-NOT: needBroadcast = true
// KEPT: dhir.observe_exit

// The deadline follows both loops. Reversing the numerical ordering cannot
// make the first loop's outputs the convergence result.
// INLINED-NOT: "dhir.converge"
// INLINED: scf.for
// INLINED: localOutputs = array<i64: 0>
// INLINED-SAME: needBroadcast = false
// INLINED: repId = 1 : i64
// INLINED: repId = 2 : i64
// INLINED-NOT: needBroadcast = true
// INLINED: "dhir.observe"(%arg0) : (memref<8xf32>) -> ()
// INLINED-NOT: "dhir.converge"
// EXIT: "dhir.observe"(%arg0)
// MPI: func.func @twice(
// MPI: call @dhir_comm_{{(allgather|bcast)}}(
// MPI-NOT: call @dhir_comm_
// MPI: mpi.barrier

func.func @twice(%a: memref<8xf32>) {
  %one = arith.constant 1.0 : f32
  %two = arith.constant 2.0 : f32
  affine.for %t = 0 to 3 {
    affine.for %i = 0 to 8 {
      affine.store %one, %a[%i] : memref<8xf32>
    }
    affine.for %i = 0 to 8 {
      affine.store %two, %a[%i] : memref<8xf32>
    }
  }
  return
}
