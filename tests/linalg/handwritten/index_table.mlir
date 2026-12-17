// REQUIRES: tier1, mpi
// DHIR-CATEGORY: codegen-regression (memory addressed with computed indices, as torch-mlir's interpolate does).
// The table %idx is computed by all the ranks, and the driver fills it with values far out of range first. The mock run
// has a GPU node next to two CPU nodes: rank 0's kernel does not run, so the other ranks address %t with whatever the
// mock returns for its rows of the table. It must be zeros, not what was in host memory.
// RUN: %run_mpi %s --driver %S/index_table_driver.c --np 4
// RUN: %run_mpi %s --driver %S/index_table_driver.c --np 3 --config %config_3_hetero --mock-gpu --gpu-ranks 1 | FileCheck %s
// CHECK: MOCK-GPU-DONE

#id = affine_map<(i) -> (i)>

func.func @index_table(%a: memref<8xi64>, %idx: memref<8xi64>, %t: memref<8xf32>, %o: memref<8xf32>) {
  %c7 = arith.constant 7 : index
  %c7_i64 = arith.constant 7 : i64
  // idx[i] = 7 - a[i]
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%a : memref<8xi64>) outs(%idx : memref<8xi64>) {
  ^bb0(%x: i64, %y: i64):
    %r = arith.subi %c7_i64, %x : i64
    linalg.yield %r : i64
  }
  // o[i] = t[idx[7 - i]]: each rank uses rows of %idx that another one computed
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%a : memref<8xi64>) outs(%o : memref<8xf32>) {
  ^bb0(%x: i64, %y: f32):
    %i = linalg.index 0 : index
    %r = arith.subi %c7, %i : index
    %e = memref.load %idx[%r] : memref<8xi64>
    %k = arith.index_cast %e : i64 to index
    %v = memref.load %t[%k] : memref<8xf32>
    linalg.yield %v : f32
  }
  return
}
