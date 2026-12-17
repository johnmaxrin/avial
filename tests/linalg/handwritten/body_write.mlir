// REQUIRES: tier1, mpi
// DHIR-CATEGORY: depgraph-regression (buffers written only in an op's body).
// Two ops store into a buffer in their bodies: a scatter into %side, which is none of its operands, and one that
// overwrites its own input %t. Every rank must then see what they wrote, as it sees an op's outputs: the lookups after
// them run on all the ranks, and the caller reads %side on the root.
// RUN: %run_mpi %s --driver %S/body_write_driver.c --np 4
// RUN: %run_mpi %s --driver %S/body_write_driver.c --np 1 --config %configs/system_config_1_cpu.json

#id = affine_map<(i) -> (i)>

func.func @body_write(%a: memref<8xf32>, %side: memref<8xf32>, %kept: memref<8xf32>, %before: memref<8xf32>,
                      %sums: memref<8xf32>, %sides: memref<8xf32>, %after: memref<8xf32>) {
  %c7 = arith.constant 7 : index
  %t = memref.alloc() : memref<8xf32>
  // t = 2a
  linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%t : memref<8xf32>)
  // kept[i] = a[i]; side[7 - i] = a[i]
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%a : memref<8xf32>) outs(%kept : memref<8xf32>) {
  ^bb0(%x: f32, %o: f32):
    %i = linalg.index 0 : index
    %r = arith.subi %c7, %i : index
    memref.store %x, %side[%r] : memref<8xf32>
    linalg.yield %x : f32
  }
  // before[i] = t[i], which must not see the next op's stores
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%t : memref<8xf32>) outs(%before : memref<8xf32>) {
  ^bb0(%x: f32, %o: f32):
    linalg.yield %x : f32
  }
  // sums[i] = t[i] + a[i]; t[i] = t[i] * t[i]
  linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel"]}
      ins(%t, %a : memref<8xf32>, memref<8xf32>) outs(%sums : memref<8xf32>) {
  ^bb0(%x: f32, %y: f32, %o: f32):
    %i = linalg.index 0 : index
    %sq = arith.mulf %x, %x : f32
    memref.store %sq, %t[%i] : memref<8xf32>
    %s = arith.addf %x, %y : f32
    linalg.yield %s : f32
  }
  // sides[i] = side[i]
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%side : memref<8xf32>) outs(%sides : memref<8xf32>) {
  ^bb0(%x: f32, %o: f32):
    linalg.yield %x : f32
  }
  // after[i] = t[7 - i]
  linalg.generic {indexing_maps = [#id], iterator_types = ["parallel"]} outs(%after : memref<8xf32>) {
  ^bb0(%o: f32):
    %i = linalg.index 0 : index
    %r = arith.subi %c7, %i : index
    %v = memref.load %t[%r] : memref<8xf32>
    linalg.yield %v : f32
  }
  memref.dealloc %t : memref<8xf32>
  return
}
