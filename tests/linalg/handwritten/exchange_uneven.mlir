// REQUIRES: tier1, mpi
// DHIR-CATEGORY: node-to-node communication
// 5 rows on 3 nodes (2, 2 and 1 rows, so the nodes' parts of a buffer differ
// in size): every rank gets all of what later ops read everywhere. %t is read
// whole by the matmul, %p by the copy into %o, and the sum of %t, which one
// task on node 0 computes, by the tasks that write %s. The driver compares %t,
// %o, %total and %bytes on every rank, and %s, which only node 0 has, there.
// RUN: %run_mpi %s --driver %S/exchange_uneven_driver.c --np 3 --config %configs/system_config_3_cpu.json | FileCheck %s
// CHECK: PASS

#id = affine_map<(i, j) -> (i, j)>
#none = affine_map<(i, j) -> ()>

func.func @exchange(%a: memref<5x5xf32>, %b: memref<5x5xf32>, %t: memref<5x5xf32>,
                    %o: memref<5x5xf32>, %total: memref<f32>, %s: memref<5x5xf32>,
                    %bytes: memref<5x5xi8>) {
  %zero = arith.constant 0.0 : f32
  linalg.add ins(%a, %b : memref<5x5xf32>, memref<5x5xf32>) outs(%t : memref<5x5xf32>)
  %p = memref.alloc() : memref<5x5xf32>
  linalg.fill ins(%zero : f32) outs(%p : memref<5x5xf32>)
  linalg.matmul ins(%a, %t : memref<5x5xf32>, memref<5x5xf32>) outs(%p : memref<5x5xf32>)
  memref.copy %p, %o : memref<5x5xf32> to memref<5x5xf32>
  memref.dealloc %p : memref<5x5xf32>

  linalg.fill ins(%zero : f32) outs(%total : memref<f32>)
  linalg.generic {indexing_maps = [#id, #none], iterator_types = ["reduction", "reduction"]}
      ins(%t : memref<5x5xf32>) outs(%total : memref<f32>) {
  ^bb0(%x: f32, %acc: f32):
    %n = arith.addf %x, %acc : f32
    linalg.yield %n : f32
  }
  linalg.generic {indexing_maps = [#id, #none, #id], iterator_types = ["parallel", "parallel"]}
      ins(%t, %total : memref<5x5xf32>, memref<f32>) outs(%s : memref<5x5xf32>) {
  ^bb0(%x: f32, %sum: f32, %out: f32):
    %n = arith.subf %x, %sum : f32
    linalg.yield %n : f32
  }

  %signs = memref.alloc() : memref<5x5xi8>
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%t : memref<5x5xf32>) outs(%signs : memref<5x5xi8>) {
  ^bb0(%x: f32, %out: i8):
    %pos = arith.cmpf ogt, %x, %zero : f32
    %n = arith.extui %pos : i1 to i8
    linalg.yield %n : i8
  }
  memref.copy %signs, %bytes : memref<5x5xi8> to memref<5x5xi8>
  memref.dealloc %signs : memref<5x5xi8>
  return
}
