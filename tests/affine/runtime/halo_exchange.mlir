// REQUIRES: tier1, mpi
// DHIR-CATEGORY: stencil, halo exchange
// Loops that read rows other nodes computed, next to a node's own: the nodes send each other only these. 19 rows, which do
// not divide by the number of ranks. The driver compares node 0's results with the same loops in C;
// ../compile/halo_exchange.mlir shows what is sent.
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/halo_exchange_driver.c --np 1 --config %configs/system_config_1_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/halo_exchange_driver.c --np 2 --config %configs/system_config_2_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/halo_exchange_driver.c --np 3 --config %configs/system_config_3_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/halo_exchange_driver.c --np 4 --config %configs/system_config_4_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/halo_exchange_driver.c --np 4 --config %configs/system_config_4_cpu_with_costs.json

// The nodes exchange the rows next to their own in each time step, and node 0 gets the results after the last one. If
// there is no step, it must keep its own: the driver gives the other nodes other contents.
func.func @time_steps(%a: memref<?x5xf32>, %b: memref<?x5xf32>, %steps: index) {
  %c = arith.constant 2.500000e-01 : f32
  affine.for %t = 0 to %steps {
    affine.for %i = 1 to 18 {
      affine.for %j = 0 to 5 {
        %x = affine.load %a[%i - 1, %j] : memref<?x5xf32>
        %y = affine.load %a[%i, %j] : memref<?x5xf32>
        %z = affine.load %a[%i + 1, %j] : memref<?x5xf32>
        %s = arith.addf %x, %y : f32
        %u = arith.addf %s, %z : f32
        %v = arith.mulf %u, %c : f32
        affine.store %v, %b[%i, %j] : memref<?x5xf32>
      }
    }
    affine.for %i = 1 to 18 {
      affine.for %j = 0 to 5 {
        %x = affine.load %b[%i, %j] : memref<?x5xf32>
        affine.store %x, %a[%i, %j] : memref<?x5xf32>
      }
    }
  }
  return
}

// A node reads up to 7 rows below its own and 2 above: on 4 ranks, those of several other nodes.
func.func @wide_halo(%a: memref<?x5xf32>, %b: memref<?x5xf32>) {
  %c = arith.constant 2.500000e-01 : f32
  affine.for %t = 0 to 4 {
    affine.for %i = 7 to 17 {
      affine.for %j = 0 to 5 {
        %x = affine.load %a[%i - 7, %j] : memref<?x5xf32>
        %y = affine.load %a[%i, %j] : memref<?x5xf32>
        %z = affine.load %a[%i + 2, %j] : memref<?x5xf32>
        %s = arith.addf %x, %y : f32
        %u = arith.addf %s, %z : f32
        %v = arith.mulf %u, %c : f32
        affine.store %v, %b[%i, %j] : memref<?x5xf32>
      }
    }
    affine.for %i = 7 to 17 {
      affine.for %j = 0 to 5 {
        %x = affine.load %b[%i, %j] : memref<?x5xf32>
        affine.store %x, %a[%i, %j] : memref<?x5xf32>
      }
    }
  }
  return
}

// The loops have other bounds, so that a node gets other rows in each: the first writes rows that the stencil only reads,
// and the last reads some that the time loop did not write.
func.func @other_bounds(%a: memref<?x5xf32>, %b: memref<?x5xf32>, %d: memref<?x5xf32>) {
  %c = arith.constant 2.500000e-01 : f32
  affine.for %i = 0 to 19 {
    affine.for %j = 0 to 5 {
      %x = affine.load %d[%i, %j] : memref<?x5xf32>
      %y = arith.addf %x, %x : f32
      affine.store %y, %a[%i, %j] : memref<?x5xf32>
    }
  }
  affine.for %t = 0 to 3 {
    affine.for %i = 1 to 18 {
      affine.for %j = 0 to 5 {
        %x = affine.load %a[%i - 1, %j] : memref<?x5xf32>
        %y = affine.load %a[%i, %j] : memref<?x5xf32>
        %z = affine.load %a[%i + 1, %j] : memref<?x5xf32>
        %s = arith.addf %x, %y : f32
        %u = arith.addf %s, %z : f32
        %v = arith.mulf %u, %c : f32
        affine.store %v, %b[%i, %j] : memref<?x5xf32>
      }
    }
    affine.for %i = 1 to 18 {
      affine.for %j = 0 to 5 {
        %x = affine.load %b[%i, %j] : memref<?x5xf32>
        affine.store %x, %a[%i, %j] : memref<?x5xf32>
      }
    }
  }
  affine.for %i = 0 to 19 {
    affine.for %j = 0 to 5 {
      %x = affine.load %a[%i, %j] : memref<?x5xf32>
      %y = arith.addf %x, %x : f32
      affine.store %y, %d[%i, %j] : memref<?x5xf32>
    }
  }
  return
}

// Both loops at the end of a step write %a, but each node other rows in them, so %a cannot wait for the last step.
func.func @two_writers(%a: memref<?x5xf32>, %b: memref<?x5xf32>) {
  %c = arith.constant 2.500000e-01 : f32
  affine.for %t = 0 to 3 {
    affine.for %i = 1 to 18 {
      affine.for %j = 0 to 5 {
        %x = affine.load %a[%i - 1, %j] : memref<?x5xf32>
        %y = affine.load %a[%i, %j] : memref<?x5xf32>
        %z = affine.load %a[%i + 1, %j] : memref<?x5xf32>
        %s = arith.addf %x, %y : f32
        %u = arith.addf %s, %z : f32
        %v = arith.mulf %u, %c : f32
        affine.store %v, %b[%i, %j] : memref<?x5xf32>
      }
    }
    affine.for %i = 1 to 18 {
      affine.for %j = 0 to 5 {
        %x = affine.load %b[%i, %j] : memref<?x5xf32>
        affine.store %x, %a[%i, %j] : memref<?x5xf32>
      }
    }
    affine.for %i = 4 to 11 {
      affine.for %j = 1 to 3 {
        %x = affine.load %b[%i, %j] : memref<?x5xf32>
        affine.store %x, %a[%i, %j] : memref<?x5xf32>
      }
    }
  }
  return
}

// Nothing outside sees %tmp, so nobody needs all of it.
func.func @private_buffer(%a: memref<?x5xf32>, %b: memref<?x5xf32>) {
  %c = arith.constant 2.500000e-01 : f32
  %tmp = memref.alloc() : memref<19x5xf32>
  affine.for %i = 0 to 19 {
    affine.for %j = 0 to 5 {
      %x = affine.load %a[%i, %j] : memref<?x5xf32>
      %y = arith.addf %x, %x : f32
      affine.store %y, %tmp[%i, %j] : memref<19x5xf32>
    }
  }
  affine.for %i = 2 to 17 {
    affine.for %j = 0 to 5 {
      %x = affine.load %tmp[%i - 2, %j] : memref<19x5xf32>
      %y = affine.load %tmp[%i, %j] : memref<19x5xf32>
      %z = affine.load %tmp[%i + 1, %j] : memref<19x5xf32>
      %s = arith.addf %x, %y : f32
      %u = arith.addf %s, %z : f32
      %v = arith.mulf %u, %c : f32
      affine.store %v, %b[%i, %j] : memref<?x5xf32>
    }
  }
  memref.dealloc %tmp : memref<19x5xf32>
  return
}

// After the time loop, a stencil reads the rows next to a node's own, and every node one row of %b.
func.func @stencil_after(%a: memref<?x5xf32>, %b: memref<?x5xf32>, %d: memref<?x5xf32>) {
  %c = arith.constant 2.500000e-01 : f32
  affine.for %t = 0 to 3 {
    affine.for %i = 1 to 18 {
      affine.for %j = 0 to 5 {
        %x = affine.load %a[%i - 1, %j] : memref<?x5xf32>
        %y = affine.load %a[%i, %j] : memref<?x5xf32>
        %z = affine.load %a[%i + 1, %j] : memref<?x5xf32>
        %s = arith.addf %x, %y : f32
        %u = arith.addf %s, %z : f32
        %v = arith.mulf %u, %c : f32
        affine.store %v, %b[%i, %j] : memref<?x5xf32>
      }
    }
    affine.for %i = 1 to 18 {
      affine.for %j = 0 to 5 {
        %x = affine.load %b[%i, %j] : memref<?x5xf32>
        affine.store %x, %a[%i, %j] : memref<?x5xf32>
      }
    }
  }
  affine.for %i = 1 to 18 {
    affine.for %j = 0 to 5 {
      %x = affine.load %a[%i - 1, %j] : memref<?x5xf32>
      %y = affine.load %a[%i, %j] : memref<?x5xf32>
      %z = affine.load %a[%i + 1, %j] : memref<?x5xf32>
      %s = arith.addf %x, %y : f32
      %u = arith.addf %s, %z : f32
      %v = arith.mulf %u, %c : f32
      affine.store %v, %d[%i, %j] : memref<?x5xf32>
    }
  }
  affine.for %i = 0 to 19 {
    affine.for %j = 0 to 5 {
      %x = affine.load %b[9, %j] : memref<?x5xf32>
      %y = affine.load %d[%i, %j] : memref<?x5xf32>
      %s = arith.addf %x, %y : f32
      affine.store %s, %d[%i, %j] : memref<?x5xf32>
    }
  }
  return
}

// One loop writes both: of %b, the next one reads rows next to a node's own, of %d all.
func.func @two_outputs(%a: memref<?x5xf32>, %b: memref<?x5xf32>, %d: memref<?x5xf32>, %e: memref<?x5xf32>) {
  %c = arith.constant 2.500000e-01 : f32
  affine.for %i = 0 to 19 {
    affine.for %j = 0 to 5 {
      %x = affine.load %a[%i, %j] : memref<?x5xf32>
      %y = arith.addf %x, %x : f32
      affine.store %y, %b[%i, %j] : memref<?x5xf32>
      %z = arith.mulf %x, %c : f32
      affine.store %z, %d[%i, %j] : memref<?x5xf32>
    }
  }
  affine.for %i = 1 to 18 {
    affine.for %j = 0 to 5 {
      %x = affine.load %b[%i - 1, %j] : memref<?x5xf32>
      %y = affine.load %b[%i + 1, %j] : memref<?x5xf32>
      %z = affine.load %d[18 - %i, %j] : memref<?x5xf32>
      %s = arith.addf %x, %y : f32
      %u = arith.addf %s, %z : f32
      affine.store %u, %e[%i, %j] : memref<?x5xf32>
    }
  }
  return
}
