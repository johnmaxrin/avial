// REQUIRES: tier1, mpi
// DHIR-CATEGORY: depgraph-regression (a loop's stores through a buffer value defined inside it; AN-16).
// Each function stores 7 into %a between two tasks, through a value defined inside the loop that is not a view: an
// arith.select, an scf.if result. dhir-to-mpi took such a store for one into the loop's own buffer, judged the loop
// pure and hoisted it ahead of the tasks, so the first task overwrote the 7s: y = 2 * (x + x) instead of 14, on any
// number of ranks. tests/linalg/compile/depgraph_inner_alias.mlir checks where the loop goes.
// RUN: %run_mpi %s --driver %S/loop_store_through_alias_driver.c --np 4
// RUN: %run_mpi %s --driver %S/loop_store_through_alias_driver.c --np 1 --config %configs/system_config_1_cpu.json

// a = x + x; (c ? a : b)[i] = 7; y = a + a
func.func @through_select(%x: memref<16xf32>, %a: memref<16xf32>, %b: memref<16xf32>, %y: memref<16xf32>,
                          %c: i1) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %f = arith.constant 7.0 : f32
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%a : memref<16xf32>)
  scf.for %i = %c0 to %c16 step %c1 {
    %s = arith.select %c, %a, %b : memref<16xf32>
    memref.store %f, %s[%i] : memref<16xf32>
  }
  linalg.add ins(%a, %a : memref<16xf32>, memref<16xf32>) outs(%y : memref<16xf32>)
  return
}

// The same through scf.if.
func.func @through_if(%x: memref<16xf32>, %a: memref<16xf32>, %b: memref<16xf32>, %y: memref<16xf32>, %c: i1) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %f = arith.constant 7.0 : f32
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%a : memref<16xf32>)
  scf.for %i = %c0 to %c16 step %c1 {
    %s = scf.if %c -> memref<16xf32> {
      scf.yield %a : memref<16xf32>
    } else {
      scf.yield %b : memref<16xf32>
    }
    memref.store %f, %s[%i] : memref<16xf32>
  }
  linalg.add ins(%a, %a : memref<16xf32>, memref<16xf32>) outs(%y : memref<16xf32>)
  return
}
