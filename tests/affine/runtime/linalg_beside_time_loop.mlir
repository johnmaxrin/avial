// REQUIRES: tier1, mpi
// DHIR-CATEGORY: time loops beside other loops
// Linalg ops before and after an affine time loop: --linalg-to-dhir makes tasks of them and --affine-to-dhir of the
// loops in the time loop. Each part reads, in reverse order, what other nodes computed in the part before it.
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --linalg-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/linalg_beside_time_loop_driver.c --np 1 --config %configs/system_config_1_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --linalg-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/linalg_beside_time_loop_driver.c --np 3 --config %configs/system_config_3_cpu.json
// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir 2>/dev/null | FileCheck %s

// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --affine-to-dhir --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --lower-replicate --task-parallel-min-work=0 | FileCheck %s --check-prefix=ARM
// ARM: "dhir.if_disjoint"(%arg0, %arg1, %arg0, %arg2, %arg1, %arg2)
// ARM: "dhir.task"
// ARM: "dhir.converge"
// ARM: "dhir.task"
// ARM: }, {
// ARM-NOT: "dhir.task"
// ARM-NOT: scf.parallel
// ARM-NOT: linalg.
// ARM: "dhir.yield"
// CHECK: linalg.add
// CHECK: "dhir.converge"
// CHECK-COUNT-2: "dhir.replicate"
// CHECK: linalg.generic

func.func @linalg_beside_time_loop(%a: memref<13xf32>, %b: memref<13xf32>, %c: memref<13xf32>) {
  linalg.add ins(%a, %a : memref<13xf32>, memref<13xf32>) outs(%b : memref<13xf32>)
  affine.for %t = 0 to 3 {
    affine.for %i = 0 to 13 {
      %x = affine.load %b[12 - %i] : memref<13xf32>
      %y = affine.load %a[%i] : memref<13xf32>
      %z = arith.addf %x, %y : f32
      affine.store %z, %c[%i] : memref<13xf32>
    }
    affine.for %i = 0 to 13 {
      %x = affine.load %c[%i] : memref<13xf32>
      affine.store %x, %b[%i] : memref<13xf32>
    }
  }
  linalg.generic {indexing_maps = [affine_map<(i) -> (12 - i)>, affine_map<(i) -> (i)>], iterator_types = ["parallel"]} ins(%b : memref<13xf32>) outs(%c : memref<13xf32>) {
  ^bb0(%x: f32, %y: f32):
    %z = arith.mulf %x, %y : f32
    linalg.yield %z : f32
  }
  return
}
