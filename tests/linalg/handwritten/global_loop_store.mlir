// REQUIRES: tier1, mpi
// DHIR-CATEGORY: depgraph-regression (two memref.get_global ops of one global)
// The tasks in the loop write @state through one memref.get_global; the copy
// after it, which every rank runs, reads all of @state through another. Before,
// the two were taken for different buffers, so ranks other than 0 copied rows
// they had never received. (In one block, dhir-bufferize would merge the two.)
// RUN: %run_mpi %s --driver %S/global_loop_store_driver.c --np 4 --config %config_4_cpu | FileCheck %s
// CHECK: PASS

memref.global "private" @state : memref<8xf32> = dense<0.0>

func.func @global_loop_store(%x: memref<8xf32>, %out: memref<8xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  scf.for %t = %c0 to %c3 step %c1 {
    %w = memref.get_global @state : memref<8xf32>
    linalg.add ins(%x, %x : memref<8xf32>, memref<8xf32>) outs(%w : memref<8xf32>)
  }
  %r = memref.get_global @state : memref<8xf32>
  memref.copy %r, %out : memref<8xf32> to memref<8xf32>
  return
}
