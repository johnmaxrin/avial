// REQUIRES: tier1, mpi
// DHIR-CATEGORY: depgraph-regression (buffers read only in an op's body).
// Three tasks read the computed buffer %t in their bodies: a lookup with constant indices; one that also takes %t as an
// operand, whose slice does not cover what its body reads; then %t is overwritten, and read again.
// RUN: %run_mpi %s --driver %S/body_read_driver.c --np 4
// RUN: %run_mpi %s --driver %S/body_read_driver.c --np 1 --config %configs/system_config_1_cpu.json

#row = affine_map<(i, j) -> (i)>
#id = affine_map<(i, j) -> (i, j)>

memref.global "private" constant @rows : memref<6xindex> = dense<[4, 3, 2, 1, 0, 4]>

func.func @body_read(%a: memref<5x3xf32>, %gather: memref<6x3xf32>, %pair: memref<5x3xf32>,
                     %again: memref<6x3xf32>) {
  %rows = memref.get_global @rows : memref<6xindex>
  %c4 = arith.constant 4 : index
  %t = memref.alloc() : memref<5x3xf32>
  // t = 2a
  linalg.add ins(%a, %a : memref<5x3xf32>, memref<5x3xf32>) outs(%t : memref<5x3xf32>)
  // gather[i, j] = t[rows[i], j]
  linalg.generic {indexing_maps = [#row, #id], iterator_types = ["parallel", "parallel"]}
      ins(%rows : memref<6xindex>) outs(%gather : memref<6x3xf32>) {
  ^bb0(%r: index, %o: f32):
    %j = linalg.index 1 : index
    %v = memref.load %t[%r, %j] : memref<5x3xf32>
    linalg.yield %v : f32
  }
  // pair[i, j] = t[i, j] + t[4 - i, j]
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%t : memref<5x3xf32>) outs(%pair : memref<5x3xf32>) {
  ^bb0(%x: f32, %o: f32):
    %i = linalg.index 0 : index
    %j = linalg.index 1 : index
    %r = arith.subi %c4, %i : index
    %y = memref.load %t[%r, %j] : memref<5x3xf32>
    %v = arith.addf %x, %y : f32
    linalg.yield %v : f32
  }
  // t = a * a
  linalg.mul ins(%a, %a : memref<5x3xf32>, memref<5x3xf32>) outs(%t : memref<5x3xf32>)
  linalg.generic {indexing_maps = [#row, #id], iterator_types = ["parallel", "parallel"]}
      ins(%rows : memref<6xindex>) outs(%again : memref<6x3xf32>) {
  ^bb0(%r: index, %o: f32):
    %j = linalg.index 1 : index
    %v = memref.load %t[%r, %j] : memref<5x3xf32>
    linalg.yield %v : f32
  }
  memref.dealloc %t : memref<5x3xf32>
  return
}
