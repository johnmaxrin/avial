// REQUIRES: tier1, mpi
// RUN: env DHIR_DISTRIBUTE_MIN_WORK=0 %run_mpi %s --driver %S/batch_axis_guard_driver.c --np 2 --config %configs/system_config_2_cpu.json
// RUN: env DHIR_DISTRIBUTE_MIN_WORK=0 %run_mpi %s --driver %S/batch_axis_guard_driver.c --np 4 --config %config_4_costs

// Two heads per batch. A 2+1 split becomes 4+2 heads. An independently
// balanced 3+3 split would read the other owner's last head in every row.
func.func @odd_heads(%in: memref<3x5x4xf32>, %out: memref<6x5x2xf32>) {
  %a = memref.alloc() : memref<3x5x4xf32>
  linalg.add ins(%in, %in : memref<3x5x4xf32>, memref<3x5x4xf32>) outs(%a : memref<3x5x4xf32>)
  %t = memref.alloc() : memref<5x3x4xf32>
  linalg.transpose ins(%a : memref<3x5x4xf32>) outs(%t : memref<5x3x4xf32>) permutation = [1, 0, 2]
  %flat = memref.collapse_shape %t [[0], [1, 2]] : memref<5x3x4xf32> into memref<5x12xf32>
  %heads = memref.expand_shape %flat [[0], [1, 2]] output_shape [5, 6, 2] : memref<5x12xf32> into memref<5x6x2xf32>
  %u = memref.alloc() : memref<6x5x2xf32>
  linalg.transpose ins(%heads : memref<5x6x2xf32>) outs(%u : memref<6x5x2xf32>) permutation = [1, 0, 2]
  memref.copy %u, %out : memref<6x5x2xf32> to memref<6x5x2xf32>
  memref.dealloc %u : memref<6x5x2xf32>
  memref.dealloc %t : memref<5x3x4xf32>
  memref.dealloc %a : memref<3x5x4xf32>
  return
}

memref.global "private" constant @projection : memref<4x4xf32> = dense<1.0>

// The host observes all sequence-major rows. The projection's 8+7 split
// at P2 bisects a sequence position. An alternate view of its output is
// read after a store through the original view.
func.func @observed_projection(%in: memref<3x5x4xf32>, %saved: memref<5x3x4xf32>, %out: memref<3x5x4xf32>) {
  %zero = arith.constant 0.0 : f32
  %c0 = arith.constant 0 : index
  %c12 = arith.constant 12 : index
  %c13 = arith.constant 13 : index
  %w = memref.get_global @projection : memref<4x4xf32>
  %a = memref.alloc() : memref<3x5x4xf32>
  linalg.add ins(%in, %in : memref<3x5x4xf32>, memref<3x5x4xf32>) outs(%a : memref<3x5x4xf32>)
  %t = memref.alloc() : memref<5x3x4xf32>
  linalg.transpose ins(%a : memref<3x5x4xf32>) outs(%t : memref<5x3x4xf32>) permutation = [1, 0, 2]
  memref.copy %t, %saved : memref<5x3x4xf32> to memref<5x3x4xf32>
  %flat = memref.collapse_shape %t [[0, 1], [2]] : memref<5x3x4xf32> into memref<15x4xf32>
  %m = memref.alloc() : memref<15x4xf32>
  linalg.fill ins(%zero : f32) outs(%m : memref<15x4xf32>)
  linalg.matmul ins(%flat, %w : memref<15x4xf32>, memref<4x4xf32>) outs(%m : memref<15x4xf32>)
  %x = memref.load %m[%c13, %c0] : memref<15x4xf32>
  memref.store %x, %m[%c12, %c0] : memref<15x4xf32>
  %seq = memref.expand_shape %m [[0, 1], [2]] output_shape [5, 3, 4] : memref<15x4xf32> into memref<5x3x4xf32>
  %u = memref.alloc() : memref<3x5x4xf32>
  linalg.transpose ins(%seq : memref<5x3x4xf32>) outs(%u : memref<3x5x4xf32>) permutation = [1, 0, 2]
  memref.copy %u, %out : memref<3x5x4xf32> to memref<3x5x4xf32>
  memref.dealloc %u : memref<3x5x4xf32>
  memref.dealloc %m : memref<15x4xf32>
  memref.dealloc %t : memref<5x3x4xf32>
  memref.dealloc %a : memref<3x5x4xf32>
  return
}

// The destination is caller storage. No explicit post-task reader is needed
// to make this transpose's output observable at function exit.
func.func @escaping_transpose(%in: memref<3x5x4xf32>, %out: memref<5x3x4xf32>) {
  %a = memref.alloc() : memref<3x5x4xf32>
  linalg.add ins(%in, %in : memref<3x5x4xf32>, memref<3x5x4xf32>) outs(%a : memref<3x5x4xf32>)
  linalg.transpose ins(%a : memref<3x5x4xf32>) outs(%out : memref<5x3x4xf32>) permutation = [1, 0, 2]
  memref.dealloc %a : memref<3x5x4xf32>
  return
}
