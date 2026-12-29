// REQUIRES: tier1, mpi
// DHIR-CATEGORY: loop index outside the first subscript, steps
// Each node must run its share with the original indices and get every row it reads.
// compile/which_loops_split.mlir checks which loops split and which need node zero.
// The last run gives the nodes shares of different sizes.
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/split_loops_driver.c --np 1 --config %configs/system_config_1_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/split_loops_driver.c --np 2 --config %configs/system_config_2_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/split_loops_driver.c --np 3 --config %configs/system_config_3_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/split_loops_driver.c --np 4 --config %configs/system_config_4_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/split_loops_driver.c --np 4 --config %configs/system_config_4_cpu_with_costs.json

// Each share must start at one of the loop's iterations, not between two.
func.func @step_two(%a: memref<?x8xf32>, %b: memref<?x8xf32>) {
  affine.for %i = 0 to 10 step 2 {
    %x = affine.load %a[%i, 0] : memref<?x8xf32>
    %y = arith.addf %x, %x : f32
    affine.store %y, %b[%i, 0] : memref<?x8xf32>
  }
  return
}

// The last iteration is 10, and %a and %b have 11 rows: the nodes must not send row 11, though it is below the bound.
func.func @step_past_end(%a: memref<11xf32>, %b: memref<11xf32>) {
  affine.for %i = 0 to 12 step 5 {
    %x = affine.load %a[%i] : memref<11xf32>
    %y = arith.addf %x, %x : f32
    affine.store %y, %b[%i] : memref<11xf32>
  }
  return
}

// Both loops go from 0 to 13, but their steps give each node other rows: on 3 ranks, and with uneven costs, the second
// reads a row of another node.
func.func @step_changes(%a: memref<?xf32>, %b: memref<?xf32>, %c: memref<?xf32>) {
  affine.for %i = 0 to 13 {
    %x = affine.load %a[%i] : memref<?xf32>
    %y = arith.addf %x, %x : f32
    affine.store %y, %b[%i] : memref<?xf32>
  }
  affine.for %i = 0 to 13 step 3 {
    %x = affine.load %b[%i] : memref<?xf32>
    affine.store %x, %c[%i] : memref<?xf32>
  }
  return
}

func.func @index_as_value(%a: memref<?x8xf32>, %b: memref<?x8xf32>) {
  affine.for %i = 0 to 10 {
    %x = affine.load %a[%i, 0] : memref<?x8xf32>
    %n = arith.index_cast %i : index to i32
    %m = arith.sitofp %n : i32 to f32
    %y = arith.addf %x, %m : f32
    affine.store %y, %b[%i, 0] : memref<?x8xf32>
  }
  return
}

// The second loop reads %t[i + j], so it needs rows after its own.
func.func @sliding_window(%a: memref<?x8xf32>, %b: memref<?x8xf32>) {
  %t = memref.alloc() : memref<16xf32>
  affine.for %i = 0 to 16 {
    %x = affine.load %a[%i floordiv 8, %i mod 8] : memref<?x8xf32>
    affine.store %x, %t[%i] : memref<16xf32>
  }
  affine.for %i = 0 to 10 {
    affine.for %j = 0 to 3 {
      %x = affine.load %t[%i + %j] : memref<16xf32>
      %s = affine.load %b[%i, 0] : memref<?x8xf32>
      %y = arith.addf %x, %s : f32
      affine.store %y, %b[%i, 0] : memref<?x8xf32>
    }
  }
  memref.dealloc %t : memref<16xf32>
  return
}

// The second loop reads rows of a 4-D buffer in reverse. Partial initialization
// keeps both loops on logical node zero until coverage can be proven.
func.func @reversed_4d(%a: memref<?x8xf32>, %b: memref<?x8xf32>) {
  %t = memref.alloc() : memref<10x2x2x2xf32>
  affine.for %i = 0 to 10 {
    affine.for %l = 0 to 2 {
      %x = affine.load %a[%i, %l] : memref<?x8xf32>
      affine.store %x, %t[%i, 0, 0, %l] : memref<10x2x2x2xf32>
    }
  }
  affine.for %i = 0 to 10 {
    affine.for %l = 0 to 2 {
      %x = affine.load %t[9 - %i, 0, 0, %l] : memref<10x2x2x2xf32>
      affine.store %x, %b[%i, %l] : memref<?x8xf32>
    }
  }
  memref.dealloc %t : memref<10x2x2x2xf32>
  return
}

// Every node reads row 0 of %b, which no iteration writes.
func.func @fixed_row(%b: memref<?x8xf32>) {
  affine.for %i = 1 to 10 {
    affine.for %j = 0 to 8 {
      %x = affine.load %b[0, %j] : memref<?x8xf32>
      %y = affine.load %b[%i, %j] : memref<?x8xf32>
      %z = arith.addf %x, %y : f32
      affine.store %z, %b[%i, %j] : memref<?x8xf32>
    }
  }
  return
}

// The inner loop's bound depends on the index of the loop that is split. %row is a buffer of each iteration's own.
func.func @triangle(%a: memref<?x8xf32>, %b: memref<?x8xf32>) {
  affine.for %i = 0 to 8 {
    %row = memref.alloca() : memref<8xf32>
    affine.for %j = 0 to affine_map<(d0) -> (d0 + 1)>(%i) {
      %x = affine.load %a[%j, %i] : memref<?x8xf32>
      affine.store %x, %row[%j] : memref<8xf32>
    }
    affine.for %j = 0 to affine_map<(d0) -> (d0 + 1)>(%i) {
      %x = affine.load %row[%i - %j] : memref<8xf32>
      affine.store %x, %b[%i, %j] : memref<?x8xf32>
    }
  }
  return
}

// Each loop names the global itself, and the second reads rows that other nodes wrote.
memref.global "private" @squares : memref<10xf32> = uninitialized
func.func @global_in_loop(%a: memref<?x8xf32>, %b: memref<?x8xf32>) {
  %g = memref.get_global @squares : memref<10xf32>
  affine.for %i = 0 to 10 {
    %x = affine.load %a[%i, 0] : memref<?x8xf32>
    %y = arith.mulf %x, %x : f32
    affine.store %y, %g[%i] : memref<10xf32>
  }
  affine.for %i = 0 to 10 {
    %h = memref.get_global @squares : memref<10xf32>
    %x = affine.load %h[9 - %i] : memref<10xf32>
    affine.store %x, %b[%i, 0] : memref<?x8xf32>
  }
  return
}

// The first loop writes %t under the name of a cast.
func.func @through_cast(%a: memref<?x8xf32>, %b: memref<?x8xf32>) {
  %t = memref.alloc() : memref<10x8xf32>
  %d = memref.cast %t : memref<10x8xf32> to memref<?x8xf32>
  affine.for %i = 0 to 10 {
    affine.for %j = 0 to 8 {
      %x = affine.load %a[%i, %j] : memref<?x8xf32>
      affine.store %x, %d[%i, %j] : memref<?x8xf32>
    }
  }
  affine.for %i = 0 to 10 {
    affine.for %j = 0 to 8 {
      %x = affine.load %t[9 - %i, %j] : memref<10x8xf32>
      affine.store %x, %b[%i, %j] : memref<?x8xf32>
    }
  }
  memref.dealloc %t : memref<10x8xf32>
  return
}

// The loop reads and writes its own rows of a part of %b, and asks for its size.
func.func @own_rows_of_view(%b: memref<?x8xf32>) {
  %c0 = arith.constant 0 : index
  %v = memref.subview %b[2, 0] [7, 8] [1, 1] : memref<?x8xf32> to memref<7x8xf32, strided<[8, 1], offset: 16>>
  affine.for %i = 0 to 7 {
    %n = memref.dim %v, %c0 : memref<7x8xf32, strided<[8, 1], offset: 16>>
    %k = arith.index_cast %n : index to i32
    %f = arith.sitofp %k : i32 to f32
    affine.for %j = 0 to 8 {
      %x = affine.load %v[%i, %j] : memref<7x8xf32, strided<[8, 1], offset: 16>>
      %y = arith.addf %x, %f : f32
      affine.store %y, %v[%i, %j] : memref<7x8xf32, strided<[8, 1], offset: 16>>
    }
  }
  return
}

// The second loop reads %t through a view that each iteration makes, of a row another node wrote.
func.func @view_of_row(%a: memref<?x8xf32>, %b: memref<?x8xf32>) {
  %t = memref.alloc() : memref<10x8xf32>
  affine.for %i = 0 to 10 {
    affine.for %j = 0 to 8 {
      %x = affine.load %a[%i, %j] : memref<?x8xf32>
      affine.store %x, %t[%i, %j] : memref<10x8xf32>
    }
  }
  affine.for %i = 0 to 10 {
    %r = affine.apply affine_map<(d0) -> (9 - d0)>(%i)
    %v = memref.subview %t[%r, 0] [1, 8] [1, 1] : memref<10x8xf32> to memref<8xf32, strided<[1], offset: ?>>
    affine.for %j = 0 to 8 {
      %x = affine.load %v[%j] : memref<8xf32, strided<[1], offset: ?>>
      affine.store %x, %b[%i, %j] : memref<?x8xf32>
    }
  }
  memref.dealloc %t : memref<10x8xf32>
  return
}
