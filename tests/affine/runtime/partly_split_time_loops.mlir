// REQUIRES: tier1, mpi
// DHIR-CATEGORY: time loops with split and unsplit loops
// Time loops of which only some inner loops are split: every node runs the rest of each iteration, with the right data
// in what it reads. The last run gives the nodes shares of different sizes.
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/partly_split_time_loops_driver.c --np 1 --config %configs/system_config_1_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/partly_split_time_loops_driver.c --np 2 --config %configs/system_config_2_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/partly_split_time_loops_driver.c --np 3 --config %configs/system_config_3_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/partly_split_time_loops_driver.c --np 4 --config %configs/system_config_4_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/partly_split_time_loops_driver.c --np 4 --config %configs/system_config_4_cpu_with_costs.json
// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir 2>/dev/null | FileCheck %s

// The first inner loop writes row %t of %b, so only the second is split.
// CHECK-LABEL: func.func @one_inner_loop
// CHECK: "dhir.converge"
// CHECK-COUNT-1: "dhir.replicate"
// CHECK-NOT: "dhir.replicate"
func.func @one_inner_loop(%a: memref<?xf32>, %b: memref<?x8xf32>) {
  affine.for %t = 0 to 4 {
    affine.for %i = 0 to 8 {
      %x = affine.load %a[%i] : memref<?xf32>
      affine.store %x, %b[%t, %i] : memref<?x8xf32>
    }
    affine.for %i = 0 to 8 {
      %x = affine.load %b[%t, 7 - %i] : memref<?x8xf32>
      %y = arith.addf %x, %x : f32
      affine.store %y, %a[%i] : memref<?xf32>
    }
  }
  return
}

// The second inner loop depends on itself and reads what the first wrote; the first reads what the second wrote.
// CHECK-LABEL: func.func @split_then_serial
// CHECK: "dhir.converge"
// CHECK-COUNT-1: "dhir.replicate"
// CHECK-NOT: "dhir.replicate"
func.func @split_then_serial(%a: memref<?xf32>, %b: memref<?xf32>) {
  affine.for %t = 0 to 3 {
    affine.for %i = 0 to 13 {
      %x = affine.load %a[12 - %i] : memref<?xf32>
      affine.store %x, %b[%i] : memref<?xf32>
    }
    affine.for %i = 1 to 13 {
      %x = affine.load %a[%i - 1] : memref<?xf32>
      %y = affine.load %b[%i] : memref<?xf32>
      %z = arith.addf %x, %y : f32
      affine.store %z, %a[%i] : memref<?xf32>
    }
  }
  return
}

// The serial observer between distributed loops requires publication at its load.
// CHECK-LABEL: func.func @store_between
// CHECK: "dhir.converge"
// CHECK: "dhir.replicate"
// CHECK: %[[LAST:.*]] = arith.constant 12 : index
// CHECK: %[[V:.*]] = memref.load {{.*}}[%[[LAST]]]
// CHECK: memref.store %[[V]],
// CHECK-COUNT-2: "dhir.replicate"
// CHECK-NOT: "dhir.replicate"
func.func @store_between(%a: memref<?xf32>, %s: memref<?xf32>) {
  %one = arith.constant 1.0 : f32
  affine.for %t = 0 to 3 {
    affine.for %i = 0 to 13 {
      %x = affine.load %a[%i] : memref<?xf32>
      %y = arith.addf %x, %one : f32
      affine.store %y, %a[%i] : memref<?xf32>
    }
    %last = affine.load %a[12] : memref<?xf32>
    affine.store %last, %s[0] : memref<?xf32>
    affine.for %i = 0 to 13 {
      %x = affine.load %a[%i] : memref<?xf32>
      %w = affine.load %s[0] : memref<?xf32>
      %y = arith.addf %x, %w : f32
      affine.store %y, %a[%i] : memref<?xf32>
    }
    affine.for %i = 0 to 13 {
      %x = affine.load %a[%i] : memref<?xf32>
      %y = arith.addf %x, %x : f32
      affine.store %y, %a[%i] : memref<?xf32>
    }
  }
  return
}
