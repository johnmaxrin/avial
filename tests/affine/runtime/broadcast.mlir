// REQUIRES: tier1, mpi
// DHIR-CATEGORY: gather, then broadcast
// After a parallel loop each node has only its own rows. Here something later needs rows another node computed, each
// time for a different reason, so rank 0 must send them out. Without that, most of them go wrong on 2, 3 or 4 ranks
// (on 1, the rows happen to be on rank 0, which has them all).
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/broadcast_driver.c --np 1 --config %configs/system_config_1_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/broadcast_driver.c --np 2 --config %configs/system_config_2_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/broadcast_driver.c --np 3 --config %configs/system_config_3_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/broadcast_driver.c --np 4 --config %configs/system_config_4_cpu.json

// The second loop covers other rows than the first, so each node's share differs.
func.func @shifted_range(%a: memref<?xf32>, %b: memref<?xf32>, %c: memref<?xf32>) {
  affine.for %i = 0 to 13 {
    %x = affine.load %a[%i] : memref<?xf32>
    %y = arith.addf %x, %x : f32
    affine.store %y, %b[%i] : memref<?xf32>
  }
  affine.for %i = 6 to 13 {
    %x = affine.load %b[%i] : memref<?xf32>
    %y = arith.addf %x, %x : f32
    affine.store %y, %c[%i] : memref<?xf32>
  }
  return
}

// The loop in between depends on its own results, so every node runs all of it.
func.func @serial_between(%a: memref<?xf32>, %b: memref<?xf32>, %c: memref<?xf32>) {
  affine.for %i = 0 to 13 {
    %x = affine.load %a[%i] : memref<?xf32>
    %y = arith.addf %x, %x : f32
    affine.store %y, %b[%i] : memref<?xf32>
  }
  affine.for %i = 1 to 13 {
    %x = affine.load %b[%i - 1] : memref<?xf32>
    %y = affine.load %b[%i] : memref<?xf32>
    %z = arith.addf %x, %y : f32
    affine.store %z, %b[%i] : memref<?xf32>
  }
  affine.for %i = 0 to 13 {
    %x = affine.load %b[%i] : memref<?xf32>
    %y = arith.addf %x, %x : f32
    affine.store %y, %c[%i] : memref<?xf32>
  }
  return
}

// The first loop that reads %t needs only its own rows; the one after it needs all of them.
func.func @second_reader(%a: memref<?x7xf32>, %t: memref<?x7xf32>, %c: memref<?x7xf32>, %d: memref<?x7xf32>) {
  affine.for %i = 0 to 7 {
    affine.for %j = 0 to 7 {
      %x = affine.load %a[%i, %j] : memref<?x7xf32>
      %y = arith.addf %x, %x : f32
      affine.store %y, %t[%i, %j] : memref<?x7xf32>
    }
  }
  affine.for %i = 0 to 7 {
    affine.for %j = 0 to 7 {
      %x = affine.load %t[%i, %j] : memref<?x7xf32>
      %y = arith.addf %x, %x : f32
      affine.store %y, %c[%i, %j] : memref<?x7xf32>
    }
  }
  affine.for %i = 0 to 7 {
    affine.for %j = 0 to 7 {
      affine.for %k = 0 to 7 {
        %x = affine.load %a[%i, %k] : memref<?x7xf32>
        %y = affine.load %t[%k, %j] : memref<?x7xf32>
        %z = affine.load %d[%i, %j] : memref<?x7xf32>
        %m = arith.mulf %x, %y : f32
        %s = arith.addf %z, %m : f32
        affine.store %s, %d[%i, %j] : memref<?x7xf32>
      }
    }
  }
  return
}

// The second loop updates %b in place, so its dhir.replicate lists %b only as a write.
func.func @in_place(%a: memref<?xf32>, %b: memref<?xf32>) {
  affine.for %i = 0 to 13 {
    %x = affine.load %a[%i] : memref<?xf32>
    %y = arith.addf %x, %x : f32
    affine.store %y, %b[%i] : memref<?xf32>
  }
  affine.for %i = 6 to 13 {
    %x = affine.load %b[%i] : memref<?xf32>
    %y = arith.addf %x, %x : f32
    affine.store %y, %b[%i] : memref<?xf32>
  }
  return
}

// The second loop reads nothing of %b, but its nodes then send whole rows of it, which include what the first wrote.
func.func @part_of_row(%a: memref<?x5xf32>, %b: memref<?x5xf32>) {
  affine.for %i = 0 to 13 {
    affine.for %j = 0 to 5 {
      %x = affine.load %a[%i, %j] : memref<?x5xf32>
      %y = arith.addf %x, %x : f32
      affine.store %y, %b[%i, %j] : memref<?x5xf32>
    }
  }
  affine.for %i = 6 to 13 {
    affine.for %j = 1 to 3 {
      %x = affine.load %a[%i, %j] : memref<?x5xf32>
      affine.store %x, %b[%i, %j] : memref<?x5xf32>
    }
  }
  return
}

// Same range, but the last row a node reads belongs to the next node.
func.func @next_row(%a: memref<?x5xf32>, %t: memref<?x5xf32>, %c: memref<?x5xf32>) {
  affine.for %i = 0 to 13 {
    affine.for %j = 0 to 5 {
      %x = affine.load %a[%i, %j] : memref<?x5xf32>
      %y = arith.addf %x, %x : f32
      affine.store %y, %t[%i, %j] : memref<?x5xf32>
    }
  }
  affine.for %i = 0 to 13 {
    affine.for %j = 0 to 5 {
      %x = affine.load %t[%i + 1, %j] : memref<?x5xf32>
      affine.store %x, %c[%i, %j] : memref<?x5xf32>
    }
  }
  return
}

// What the second loop writes is read by the first one, in the next time step.
func.func @next_iteration(%a: memref<?xf32>, %c: memref<?xf32>, %d: memref<?xf32>) {
  affine.for %t = 0 to 6 {
    affine.for %i = 1 to 14 {
      %x = affine.load %c[%i - 1] : memref<?xf32>
      %y = affine.load %c[%i + 1] : memref<?xf32>
      %z = arith.addf %x, %y : f32
      affine.store %z, %a[%i] : memref<?xf32>
    }
    affine.for %i = 1 to 14 {
      %x = affine.load %a[%i] : memref<?xf32>
      affine.store %x, %c[%i] : memref<?xf32>
    }
    affine.for %i = 1 to 14 {
      %x = affine.load %a[%i] : memref<?xf32>
      %y = arith.addf %x, %x : f32
      affine.store %y, %d[%i] : memref<?xf32>
    }
  }
  return
}

// The next three read b[0], which only the first node computed, through another value: arith.select, an scf.if result
// and a loop's iter_arg. Every node then uses it in the last loop. Without the broadcast the first two go wrong on 2 or
// more ranks; the third still came out right in our runs, so for it only compile/broadcast.mlir shows the difference.
func.func @through_select(%a: memref<?xf32>, %b: memref<?xf32>, %c: memref<?xf32>, %flag: i32) {
  affine.for %i = 0 to 13 {
    %x = affine.load %a[%i] : memref<?xf32>
    %y = arith.addf %x, %x : f32
    affine.store %y, %b[%i] : memref<?xf32>
  }
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0 : i32
  %cond = arith.cmpi ne, %flag, %zero : i32
  %m = arith.select %cond, %b, %a : memref<?xf32>
  %first = memref.load %m[%c0] : memref<?xf32>
  affine.for %i = 0 to 13 {
    %x = affine.load %a[%i] : memref<?xf32>
    %y = arith.addf %x, %first : f32
    affine.store %y, %c[%i] : memref<?xf32>
  }
  return
}

func.func @through_if(%a: memref<?xf32>, %b: memref<?xf32>, %c: memref<?xf32>, %flag: i32) {
  affine.for %i = 0 to 13 {
    %x = affine.load %a[%i] : memref<?xf32>
    %y = arith.addf %x, %x : f32
    affine.store %y, %b[%i] : memref<?xf32>
  }
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0 : i32
  %cond = arith.cmpi ne, %flag, %zero : i32
  %m = scf.if %cond -> memref<?xf32> {
    scf.yield %b : memref<?xf32>
  } else {
    scf.yield %a : memref<?xf32>
  }
  %first = memref.load %m[%c0] : memref<?xf32>
  affine.for %i = 0 to 13 {
    %x = affine.load %a[%i] : memref<?xf32>
    %y = arith.addf %x, %first : f32
    affine.store %y, %c[%i] : memref<?xf32>
  }
  return
}

func.func @through_iter_arg(%a: memref<?xf32>, %b: memref<?xf32>, %c: memref<?xf32>) {
  affine.for %i = 0 to 13 {
    %x = affine.load %a[%i] : memref<?xf32>
    %y = arith.addf %x, %x : f32
    affine.store %y, %b[%i] : memref<?xf32>
  }
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %init = arith.constant 0.000000e+00 : f32
  %r:2 = scf.for %k = %c0 to %c1 step %c1 iter_args(%m = %b, %s = %init) -> (memref<?xf32>, f32) {
    %v = memref.load %m[%c0] : memref<?xf32>
    scf.yield %m, %v : memref<?xf32>, f32
  }
  affine.for %i = 0 to 13 {
    %x = affine.load %a[%i] : memref<?xf32>
    %y = arith.addf %x, %r#1 : f32
    affine.store %y, %c[%i] : memref<?xf32>
  }
  return
}

// The next two read %b[0] without naming %b: a called function reads the global that %b is, and an llvm.load goes
// through a pointer. The nodes that need the result must have had all of %b before.
memref.global "private" @doubled : memref<13xf32> = uninitialized
func.func private @first_doubled(%out: memref<?xf32>) {
  %c0 = arith.constant 0 : index
  %g = memref.get_global @doubled : memref<13xf32>
  %x = memref.load %g[%c0] : memref<13xf32>
  memref.store %x, %out[%c0] : memref<?xf32>
  return
}
func.func @through_call(%a: memref<?xf32>, %first: memref<?xf32>, %c: memref<?xf32>) {
  %b = memref.get_global @doubled : memref<13xf32>
  affine.for %i = 0 to 13 {
    %x = affine.load %a[%i] : memref<?xf32>
    %y = arith.addf %x, %x : f32
    affine.store %y, %b[%i] : memref<13xf32>
  }
  func.call @first_doubled(%first) : (memref<?xf32>) -> ()
  affine.for %i = 0 to 13 {
    %x = affine.load %a[%i] : memref<?xf32>
    %f = affine.load %first[0] : memref<?xf32>
    %y = arith.addf %x, %f : f32
    affine.store %y, %c[%i] : memref<?xf32>
  }
  return
}

func.func @through_pointer(%a: memref<?xf32>, %b: memref<?xf32>, %c: memref<?xf32>) {
  affine.for %i = 0 to 13 {
    %x = affine.load %a[%i] : memref<?xf32>
    %y = arith.addf %x, %x : f32
    affine.store %y, %b[%i] : memref<?xf32>
  }
  %address = memref.extract_aligned_pointer_as_index %b : memref<?xf32> -> index
  %int = arith.index_cast %address : index to i64
  %pointer = llvm.inttoptr %int : i64 to !llvm.ptr
  %first = llvm.load %pointer : !llvm.ptr -> f32
  affine.for %i = 0 to 13 {
    %x = affine.load %a[%i] : memref<?xf32>
    %y = arith.addf %x, %first : f32
    affine.store %y, %c[%i] : memref<?xf32>
  }
  return
}
