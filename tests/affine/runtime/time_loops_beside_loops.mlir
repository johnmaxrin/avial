// REQUIRES: tier1, mpi
// DHIR-CATEGORY: time loops beside other loops
// Functions with a time loop, whose inner loops are split, and other loops before, after or between: each part must see
// what the parts before it wrote, once, and in program order. The last run gives the nodes shares of different sizes.
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/time_loops_beside_loops_driver.c --np 1 --config %configs/system_config_1_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/time_loops_beside_loops_driver.c --np 3 --config %configs/system_config_3_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/time_loops_beside_loops_driver.c --np 4 --config %configs/system_config_4_cpu_with_costs.json
// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir 2>/dev/null | FileCheck %s

// CHECK-LABEL: func.func @before_and_after
// CHECK: "dhir.replicate"
// CHECK: "dhir.converge"
// CHECK-COUNT-3: "dhir.replicate"
// CHECK-LABEL: func.func @two_time_loops
// CHECK: "dhir.converge"
// CHECK-COUNT-2: "dhir.replicate"
// CHECK: scf.for
// CHECK: "dhir.converge"
// CHECK-COUNT-2: "dhir.replicate"
// CHECK-LABEL: func.func @scalars_around
// CHECK: "dhir.replicate"
// CHECK: "dhir.converge"
// CHECK-COUNT-2: "dhir.replicate"
// CHECK-NOT: "dhir.replicate"

// The time loop reads what other nodes computed in the first loop, and the last loop what they did in the time loop.
func.func @before_and_after(%a: memref<?xf32>, %b: memref<?xf32>, %c: memref<?xf32>, %d: memref<?xf32>) {
  affine.for %i = 0 to 15 {
    %x = affine.load %a[%i] : memref<?xf32>
    %y = arith.addf %x, %x : f32
    affine.store %y, %b[%i] : memref<?xf32>
  }
  affine.for %t = 0 to 4 {
    affine.for %i = 1 to 14 {
      %x = affine.load %b[%i - 1] : memref<?xf32>
      %y = affine.load %b[%i + 1] : memref<?xf32>
      %z = arith.addf %x, %y : f32
      affine.store %z, %c[%i] : memref<?xf32>
    }
    affine.for %i = 1 to 14 {
      %x = affine.load %c[%i] : memref<?xf32>
      affine.store %x, %b[%i] : memref<?xf32>
    }
  }
  affine.for %i = 0 to 15 {
    %x = affine.load %b[14 - %i] : memref<?xf32>
    %y = affine.load %d[%i] : memref<?xf32>
    %z = arith.addf %x, %y : f32
    affine.store %z, %d[%i] : memref<?xf32>
  }
  return
}

// Two time loops, with a loop between them that every node runs whole, and a buffer that lives across all three.
func.func @two_time_loops(%a: memref<?xf32>, %b: memref<?xf32>, %s: memref<?xf32>) {
  %half = arith.constant 0.5 : f32
  %tmp = memref.alloc() : memref<15xf32>
  affine.for %t = 0 to 3 {
    affine.for %i = 0 to 15 {
      %x = affine.load %a[14 - %i] : memref<?xf32>
      affine.store %x, %tmp[%i] : memref<15xf32>
    }
    affine.for %i = 0 to 15 {
      %x = affine.load %tmp[%i] : memref<15xf32>
      %y = affine.load %a[%i] : memref<?xf32>
      %z = arith.addf %x, %y : f32
      affine.store %z, %a[%i] : memref<?xf32>
    }
  }
  affine.for %i = 0 to 15 {
    %x = affine.load %tmp[%i] : memref<15xf32>
    %y = affine.load %s[0] : memref<?xf32>
    %z = arith.addf %x, %y : f32
    affine.store %z, %s[0] : memref<?xf32>
  }
  affine.for %t = 0 to 2 {
    affine.for %i = 0 to 15 {
      %x = affine.load %s[0] : memref<?xf32>
      %y = affine.load %b[14 - %i] : memref<?xf32>
      %z = arith.addf %x, %y : f32
      affine.store %z, %tmp[%i] : memref<15xf32>
    }
    affine.for %i = 0 to 15 {
      %x = affine.load %tmp[%i] : memref<15xf32>
      %y = arith.mulf %x, %half : f32
      affine.store %y, %b[%i] : memref<?xf32>
    }
  }
  memref.dealloc %tmp : memref<15xf32>
  return
}

// Ops with memory effects come first and last, outside any loop.
func.func @scalars_around(%a: memref<?xf32>, %b: memref<?xf32>, %s: memref<?xf32>) {
  %first = affine.load %a[3] : memref<?xf32>
  affine.store %first, %s[1] : memref<?xf32>
  affine.for %i = 0 to 15 {
    %x = affine.load %s[1] : memref<?xf32>
    affine.store %x, %b[%i] : memref<?xf32>
  }
  affine.for %t = 1 to 4 {
    affine.for %i = 0 to 15 {
      %x = affine.load %b[14 - %i] : memref<?xf32>
      %y = affine.load %s[%t] : memref<?xf32>
      %z = arith.addf %x, %y : f32
      affine.store %z, %a[%i] : memref<?xf32>
    }
    affine.for %i = 0 to 15 {
      %x = affine.load %a[%i] : memref<?xf32>
      affine.store %x, %b[%i] : memref<?xf32>
    }
  }
  %last = affine.load %a[9] : memref<?xf32>
  affine.store %last, %s[0] : memref<?xf32>
  return
}
