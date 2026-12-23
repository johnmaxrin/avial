// REQUIRES: tier1, mpi
// DHIR-CATEGORY: loops that every node runs whole
// Loops that cannot be split over the nodes, because their iterations depend on each other or do not write rows of
// their own. compile/which_loops_split.mlir shows why for each. Every node must run all of such a loop, with the right
// data in what it reads, and so have the full result. The last run gives the nodes shares of different sizes.
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/unsplit_loops_driver.c --np 1 --config %configs/system_config_1_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/unsplit_loops_driver.c --np 2 --config %configs/system_config_2_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/unsplit_loops_driver.c --np 3 --config %configs/system_config_3_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/unsplit_loops_driver.c --np 4 --config %configs/system_config_4_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/unsplit_loops_driver.c --np 4 --config %configs/system_config_4_cpu_with_costs.json

func.func @one_row(%a: memref<?x8xf32>, %b: memref<?x8xf32>) {
  affine.for %i = 0 to 8 {
    %x = affine.load %a[0, %i] : memref<?x8xf32>
    %y = arith.addf %x, %x : f32
    affine.store %y, %b[0, %i] : memref<?x8xf32>
  }
  return
}

func.func @by_columns(%a: memref<?x8xf32>, %b: memref<?x8xf32>) {
  affine.for %i = 0 to 8 {
    affine.for %j = 0 to 10 {
      %x = affine.load %a[%j, %i] : memref<?x8xf32>
      affine.store %x, %b[%j, %i] : memref<?x8xf32>
    }
  }
  return
}

// The last iteration must win. No read depends on a write: one store writes the same element again and again.
func.func @last_writer(%a: memref<?x8xf32>, %b: memref<?x8xf32>) {
  affine.for %i = 0 to 10 {
    affine.for %j = 0 to 8 {
      %x = affine.load %a[%i, %j] : memref<?x8xf32>
      affine.store %x, %b[0, %j] : memref<?x8xf32>
    }
  }
  return
}

// The dependence is between a memref.load and a memref.store, not the affine ops.
func.func @memref_op_sum(%a: memref<?x8xf32>, %b: memref<?x8xf32>) {
  %c0 = arith.constant 0 : index
  affine.for %i = 0 to 10 {
    %x = affine.load %a[%i, 0] : memref<?x8xf32>
    %s = memref.load %b[%c0, %c0] : memref<?x8xf32>
    %y = arith.addf %x, %s : f32
    memref.store %y, %b[%c0, %c0] : memref<?x8xf32>
  }
  return
}

// Neither inner loop writes a row that its own index picks: the first writes row %t of %b, and depends on itself; the
// second writes row 0 of %a.
func.func @row_of_outer_loop(%a: memref<?x8xf32>, %b: memref<?x8xf32>) {
  affine.for %t = 1 to 10 {
    affine.for %i = 1 to 8 {
      %x = affine.load %b[%t, %i - 1] : memref<?x8xf32>
      %z = affine.load %a[0, %i] : memref<?x8xf32>
      %y = arith.addf %x, %z : f32
      affine.store %y, %b[%t, %i] : memref<?x8xf32>
    }
    affine.for %i = 1 to 8 {
      %x = affine.load %b[%t, %i] : memref<?x8xf32>
      affine.store %x, %a[0, %i] : memref<?x8xf32>
    }
  }
  return
}

// The dependence analysis does not handle the subscript of the load.
func.func @unknown_subscript(%b: memref<?xf32>, %n: index) {
  affine.for %i = 0 to 13 {
    %x = affine.load %b[%i mod symbol(%n)] : memref<?xf32>
    %y = affine.load %b[%i] : memref<?xf32>
    %z = arith.addf %x, %y : f32
    affine.store %z, %b[%i] : memref<?xf32>
  }
  return
}

// The loop goes past the end of %b, but writes nothing there.
func.func @guarded_end(%a: memref<?xf32>, %b: memref<?xf32>) {
  affine.for %i = 0 to 40 {
    affine.if affine_set<(d0) : (12 - d0 >= 0)>(%i) {
      %x = affine.load %a[%i] : memref<?xf32>
      affine.store %x, %b[%i] : memref<?xf32>
    }
  }
  return
}

// The loops around the one that is not split are: it reads rows the first one computed on other nodes, and the last
// one reads what it wrote.
func.func @columns_between(%a: memref<?x8xf32>, %t: memref<?x8xf32>, %c: memref<?x8xf32>) {
  affine.for %i = 0 to 10 {
    affine.for %j = 0 to 8 {
      %x = affine.load %a[%i, %j] : memref<?x8xf32>
      %y = arith.addf %x, %x : f32
      affine.store %y, %t[%i, %j] : memref<?x8xf32>
    }
  }
  affine.for %j = 1 to 8 {
    affine.for %i = 0 to 10 {
      %x = affine.load %t[%i, 0] : memref<?x8xf32>
      %y = affine.load %t[%i, %j] : memref<?x8xf32>
      %z = arith.addf %x, %y : f32
      affine.store %z, %t[%i, %j] : memref<?x8xf32>
    }
  }
  affine.for %i = 0 to 10 {
    affine.for %j = 0 to 8 {
      %x = affine.load %t[9 - %i, %j] : memref<?x8xf32>
      affine.store %x, %c[%i, %j] : memref<?x8xf32>
    }
  }
  return
}

// The first loop is split. The time loop is not, as it is not the function's only loop.
func.func @time_loop_second(%a: memref<?xf32>, %b: memref<?xf32>, %c: memref<?xf32>) {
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
  return
}
