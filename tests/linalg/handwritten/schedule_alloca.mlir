// REQUIRES: tier1, mpi
// DHIR-CATEGORY: memory (stack temporaries of a schedule).
// A function's memref.alloca ops go into its dhir.schedule, which is their
// allocation scope, and dhir-to-mpi clones each once, at the top of the
// function, before any rank's scf.if. Here the tasks of linalg.add, on
// different ranks, each write their rows of the stack buffer %t, and the
// copies read all of it, through a second, dynamically sized stack buffer.
// RUN: %run_mpi %s --driver %S/schedule_alloca_driver.c --np 4
// RUN: %run_mpi %s --driver %S/schedule_alloca_driver.c --np 2
// RUN: %run_mpi %s --driver %S/schedule_alloca_driver.c --np 1 --config %configs/system_config_1_cpu.json

func.func @schedule_alloca(%a: memref<8x4xf32>, %b: memref<8x4xf32>, %out: memref<8x4xf32>, %out2: memref<8x4xf32>) {
  %c0 = arith.constant 0 : index
  %t = memref.alloca() : memref<8x4xf32>
  linalg.add ins(%a, %b : memref<8x4xf32>, memref<8x4xf32>) outs(%t : memref<8x4xf32>)
  linalg.mul ins(%t, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%out : memref<8x4xf32>)
  %d = memref.dim %a, %c0 : memref<8x4xf32>
  %u = memref.alloca(%d) : memref<?x4xf32>
  %tc = memref.cast %t : memref<8x4xf32> to memref<?x4xf32>
  memref.copy %tc, %u : memref<?x4xf32> to memref<?x4xf32>
  %uc = memref.cast %u : memref<?x4xf32> to memref<8x4xf32>
  memref.copy %uc, %out2 : memref<8x4xf32> to memref<8x4xf32>
  return
}
