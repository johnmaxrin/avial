// REQUIRES: tier1, mpi
// DHIR-CATEGORY: loops with bounds known at run time
// Split loops whose bounds are arguments or depend on an enclosing time loop: each node works out its rows when the
// program runs. The driver calls them with sizes from 0, fewer than there are nodes, up to the size of the buffers, and
// @guarded with bounds outside them. The last run gives the nodes shares of different sizes.
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/run_time_bounds_driver.c --np 1 --config %configs/system_config_1_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/run_time_bounds_driver.c --np 3 --config %configs/system_config_3_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/run_time_bounds_driver.c --np 4 --config %configs/system_config_4_cpu_with_costs.json
// RUN: %dhir_opt %s %config_4_cpu --affine-to-dhir 2>/dev/null | FileCheck %s

// Argument bounds may be split. A load alone cannot prove agreement on
// the bound of the following loop, even when its producer was split.
// CHECK-COUNT-8: "dhir.replicate"
// CHECK-LABEL: func.func @loaded_size
// CHECK: "dhir.replicate"
// CHECK: arith.index_cast
// CHECK-NOT: "dhir.replicate"
// CHECK-LABEL: func.func @two_sizes
// CHECK-COUNT-2: "dhir.replicate"
// CHECK-LABEL: func.func @own_rows_change
// CHECK-COUNT-2: "dhir.replicate"
// CHECK-LABEL: func.func @size_from_time_loop
// CHECK-COUNT-2: "dhir.replicate"
// CHECK: arith.index_cast
// CHECK-NOT: "dhir.replicate"

// The first two loops give each node the same rows; the third needs rows of other nodes.
func.func @size_argument(%a: memref<?x5xf32>, %b: memref<?x5xf32>, %c: memref<?x5xf32>, %n: index) {
  affine.for %i = 0 to %n {
    affine.for %j = 0 to 5 {
      %x = affine.load %a[%i, %j] : memref<?x5xf32>
      %y = arith.addf %x, %x : f32
      affine.store %y, %b[%i, %j] : memref<?x5xf32>
    }
  }
  affine.for %i = 0 to %n {
    affine.for %j = 0 to 5 {
      %x = affine.load %b[%i, 4 - %j] : memref<?x5xf32>
      %y = affine.load %a[%i, %j] : memref<?x5xf32>
      %z = arith.addf %x, %y : f32
      affine.store %z, %c[%i, %j] : memref<?x5xf32>
    }
  }
  affine.for %i = 0 to %n {
    affine.for %j = 0 to 5 {
      %x = affine.load %c[symbol(%n) - %i - 1, %j] : memref<?x5xf32>
      affine.store %x, %b[%i, %j] : memref<?x5xf32>
    }
  }
  return
}

// Rows between the iterations must keep their values.
func.func @start_and_step(%a: memref<?x5xf32>, %b: memref<?x5xf32>, %m: index, %n: index) {
  affine.for %i = %m to %n step 3 {
    affine.for %j = 0 to 5 {
      %x = affine.load %a[%i, %j] : memref<?x5xf32>
      affine.store %x, %b[%i, %j] : memref<?x5xf32>
    }
  }
  return
}

// The bounds are the larger and the smaller of two values.
func.func @max_and_min(%a: memref<?x5xf32>, %b: memref<?x5xf32>, %m: index, %n: index) {
  affine.for %i = max affine_map<(d0) -> (d0 - 4, 2)>(%m) to min affine_map<(d0) -> (d0 + 1, 12)>(%n) {
    affine.for %j = 0 to 5 {
      %x = affine.load %a[%i, %j] : memref<?x5xf32>
      affine.store %x, %b[%i, %j] : memref<?x5xf32>
    }
  }
  return
}

// The condition keeps the loop inside the buffers, which have 13 rows, but not its bounds: the first iterations are
// before their start and the last ones after their end.
func.func @guarded(%a: memref<?x5xf32>, %b: memref<?x5xf32>, %m: index, %n: index) {
  affine.for %i = %m to %n {
    affine.if affine_set<(d0) : (d0 >= 0, 12 - d0 >= 0)>(%i) {
      affine.for %j = 0 to 5 {
        %x = affine.load %a[%i, %j] : memref<?x5xf32>
        affine.store %x, %b[%i, %j] : memref<?x5xf32>
      }
    }
  }
  return
}

// In iteration %t, the first inner loop writes the rows below row %t, and the second the rows up to it.
func.func @depends_on_time_loop(%a: memref<?x5xf32>, %b: memref<?x5xf32>, %n: index) {
  affine.for %t = 0 to %n {
    affine.for %i = affine_map<(d0) -> (d0 + 1)>(%t) to %n {
      affine.for %j = 0 to 5 {
        %x = affine.load %a[%t, %j] : memref<?x5xf32>
        %y = affine.load %b[%i, %j] : memref<?x5xf32>
        %z = arith.addf %x, %y : f32
        affine.store %z, %b[%i, %j] : memref<?x5xf32>
      }
    }
    affine.for %i = 0 to affine_map<(d0) -> (d0 + 1)>(%t) {
      affine.for %j = 0 to 5 {
        %x = affine.load %b[symbol(%n) - 1, 4 - %j] : memref<?x5xf32>
        %y = affine.load %a[%i, %j] : memref<?x5xf32>
        %z = arith.addf %x, %y : f32
        affine.store %z, %a[%i, %j] : memref<?x5xf32>
      }
    }
  }
  return
}

// The number of rows is read from a buffer that another split loop wrote.
func.func @loaded_size(%size: memref<?xi32>, %a: memref<?x5xf32>, %b: memref<?x5xf32>) {
  affine.for %i = 0 to 13 {
    %x = affine.load %size[%i] : memref<?xi32>
    %y = arith.addi %x, %x : i32
    affine.store %y, %size[%i] : memref<?xi32>
  }
  %x = affine.load %size[12] : memref<?xi32>
  %n = arith.index_cast %x : i32 to index
  affine.for %i = 0 to %n {
    affine.for %j = 0 to 5 {
      %y = affine.load %a[%i, %j] : memref<?x5xf32>
      affine.store %y, %b[%i, %j] : memref<?x5xf32>
    }
  }
  return
}

// Unless %m and %n are equal, a node reads rows of %b in the second loop that another one wrote in the first.
func.func @two_sizes(%a: memref<?x5xf32>, %b: memref<?x5xf32>, %c: memref<?x5xf32>, %m: index, %n: index) {
  affine.for %i = 0 to %m {
    %x = affine.load %a[%i, 1] : memref<?x5xf32>
    affine.store %x, %b[%i, 0] : memref<?x5xf32>
  }
  affine.for %i = 0 to %n {
    %x = affine.load %b[%i, 0] : memref<?x5xf32>
    affine.store %x, %c[%i, 2] : memref<?x5xf32>
  }
  return
}

// The first inner loop uses only the row its index picks of what it wrote in the iteration of %t before, but a node's
// rows are other ones there.
func.func @own_rows_change(%a: memref<?x5xf32>, %b: memref<?x5xf32>, %c: memref<?x5xf32>, %n: index) {
  affine.for %t = 0 to %n {
    affine.for %i = affine_map<(d0) -> (d0 + 1)>(%t) to %n {
      affine.for %j = 0 to 5 {
        %x = affine.load %a[%t, %j] : memref<?x5xf32>
        %y = affine.load %b[%i, %j] : memref<?x5xf32>
        %z = arith.addf %x, %y : f32
        affine.store %z, %b[%i, %j] : memref<?x5xf32>
      }
    }
    affine.for %i = 0 to 13 {
      %x = affine.load %a[%t, 0] : memref<?x5xf32>
      %y = affine.load %c[%i, 0] : memref<?x5xf32>
      %z = arith.addf %x, %y : f32
      affine.store %z, %c[%i, 0] : memref<?x5xf32>
    }
  }
  return
}

// The first time loop, which may have no iterations, computes the bound of the loops in the second one.
func.func @size_from_time_loop(%size: memref<?xi32>, %a: memref<?x5xf32>, %b: memref<?x5xf32>, %m: index, %n: index) {
  %one = arith.constant 1 : i32
  affine.for %t = 1 to %m step 2 {
    affine.for %i = 0 to 13 {
      %x = affine.load %a[12 - %i, 0] : memref<?x5xf32>
      affine.store %x, %b[%i, 0] : memref<?x5xf32>
    }
    affine.for %i = 0 to 13 {
      %x = affine.load %size[%i] : memref<?xi32>
      %y = arith.addi %x, %one : i32
      affine.store %y, %size[%i] : memref<?xi32>
    }
  }
  %x = affine.load %size[12] : memref<?xi32>
  %k = arith.index_cast %x : i32 to index
  affine.for %t = 0 to %n {
    affine.for %i = 0 to %k {
      %y = affine.load %b[12 - %i, 0] : memref<?x5xf32>
      affine.store %y, %a[%i, 0] : memref<?x5xf32>
    }
    affine.for %i = 0 to %k {
      %y = affine.load %a[%i, 0] : memref<?x5xf32>
      affine.store %y, %b[%i, 0] : memref<?x5xf32>
    }
  }
  return
}
