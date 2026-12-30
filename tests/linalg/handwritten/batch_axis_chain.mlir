// REQUIRES: tier1, mpi
// RUN: env DHIR_DISTRIBUTE_MIN_WORK=0 %run_mpi %s --driver %S/batch_axis_chain_driver.c --np 2 --config %configs/system_config_2_cpu.json
// A private [B,S,E] -> [S,B,E] -> [3,S,B,1,E] chain. The last
// three transposes consume [S,B*H,D] views at different offsets. The bias
// also uses the global batch index, including in the second owner's slice.
#id = affine_map<(i, j, k) -> (i, j, k)>
#weight = affine_map<(i, j, k) -> (j, k)>
#bias = affine_map<(i, j, k) -> (k)>
memref.global "private" constant @weight : memref<6x18xf32> =
    dense<[[-3., -1., 1., 3., -2., 0., 2., -3., -1., 1., 3., -2., 0., 2., -3., -1., 1., 3.],
           [-2., 0., 2., -3., -1., 1., 3., -2., 0., 2., -3., -1., 1., 3., -2., 0., 2., -3.],
           [-1., 1., 3., -2., 0., 2., -3., -1., 1., 3., -2., 0., 2., -3., -1., 1., 3., -2.],
           [0., 2., -3., -1., 1., 3., -2., 0., 2., -3., -1., 1., 3., -2., 0., 2., -3., -1.],
           [1., 3., -2., 0., 2., -3., -1., 1., 3., -2., 0., 2., -3., -1., 1., 3., -2., 0.],
           [2., -3., -1., 1., 3., -2., 0., 2., -3., -1., 1., 3., -2., 0., 2., -3., -1., 1.]]>
memref.global "private" constant @bias : memref<18xf32> =
    dense<[0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15., 16., 17.]>

func.func @batch_axis_chain(%in: memref<4x5x6xf32>, %out: memref<8x5x3xf32>) {
  %zero = arith.constant 0.0 : f32
  %weight = memref.get_global @weight : memref<6x18xf32>
  %bias = memref.get_global @bias : memref<18xf32>
  %a = memref.alloc() : memref<4x5x6xf32>
  linalg.add ins(%in, %in : memref<4x5x6xf32>, memref<4x5x6xf32>) outs(%a : memref<4x5x6xf32>)
  %t = memref.alloc() : memref<5x4x6xf32>
  linalg.transpose ins(%a : memref<4x5x6xf32>) outs(%t : memref<5x4x6xf32>) permutation = [1, 0, 2]
  %w = memref.alloc() : memref<5x6x18xf32>
  linalg.generic {indexing_maps = [#weight, #id], iterator_types = ["parallel", "parallel", "parallel"]}
    ins(%weight : memref<6x18xf32>) outs(%w : memref<5x6x18xf32>) {
  ^bb0(%x: f32, %o: f32):
    linalg.yield %x : f32
  }
  %m = memref.alloc() : memref<5x4x18xf32>
  linalg.fill ins(%zero : f32) outs(%m : memref<5x4x18xf32>)
  linalg.batch_matmul ins(%t, %w : memref<5x4x6xf32>, memref<5x6x18xf32>) outs(%m : memref<5x4x18xf32>)
  linalg.generic {indexing_maps = [#id, #bias, #id], iterator_types = ["parallel", "parallel", "parallel"]}
    ins(%m, %bias : memref<5x4x18xf32>, memref<18xf32>) outs(%m : memref<5x4x18xf32>) {
  ^bb0(%x: f32, %y: f32, %o: f32):
    %z = arith.addf %x, %y : f32
    %batch = linalg.index 1 : index
    %i = arith.index_cast %batch : index to i32
    %b = arith.sitofp %i : i32 to f32
    %value = arith.addf %z, %b : f32
    linalg.yield %value : f32
  }
  %expanded = memref.expand_shape %m [[0, 1], [2], [3, 4]] output_shape [1, 5, 4, 3, 6] : memref<5x4x18xf32> into memref<1x5x4x3x6xf32>
  %p = memref.alloc() : memref<3x5x4x1x6xf32>
  linalg.transpose ins(%expanded : memref<1x5x4x3x6xf32>) outs(%p : memref<3x5x4x1x6xf32>) permutation = [3, 1, 2, 0, 4]
  %qkv = memref.collapse_shape %p [[0], [1], [2, 3], [4]] : memref<3x5x4x1x6xf32> into memref<3x5x4x6xf32>
  %v0 = memref.subview %qkv[0, 0, 0, 0] [1, 5, 4, 6] [1, 1, 1, 1]
    : memref<3x5x4x6xf32> to memref<1x5x4x6xf32, strided<[120, 24, 6, 1]>>
  %c0 = memref.collapse_shape %v0 [[0, 1], [2, 3]]
    : memref<1x5x4x6xf32, strided<[120, 24, 6, 1]>> into memref<5x24xf32, strided<[24, 1]>>
  %h0 = memref.expand_shape %c0 [[0], [1, 2]] output_shape [5, 8, 3]
    : memref<5x24xf32, strided<[24, 1]>> into memref<5x8x3xf32, strided<[24, 3, 1]>>
  %r0 = memref.alloc() : memref<8x5x3xf32>
  linalg.transpose ins(%h0 : memref<5x8x3xf32, strided<[24, 3, 1]>>) outs(%r0 : memref<8x5x3xf32>) permutation = [1, 0, 2]
  %v1 = memref.subview %qkv[1, 0, 0, 0] [1, 5, 4, 6] [1, 1, 1, 1]
    : memref<3x5x4x6xf32> to memref<1x5x4x6xf32, strided<[120, 24, 6, 1], offset: 120>>
  %c1 = memref.collapse_shape %v1 [[0, 1], [2, 3]]
    : memref<1x5x4x6xf32, strided<[120, 24, 6, 1], offset: 120>> into memref<5x24xf32, strided<[24, 1], offset: 120>>
  %h1 = memref.expand_shape %c1 [[0], [1, 2]] output_shape [5, 8, 3]
    : memref<5x24xf32, strided<[24, 1], offset: 120>> into memref<5x8x3xf32, strided<[24, 3, 1], offset: 120>>
  %r1 = memref.alloc() : memref<8x5x3xf32>
  linalg.transpose ins(%h1 : memref<5x8x3xf32, strided<[24, 3, 1], offset: 120>>) outs(%r1 : memref<8x5x3xf32>) permutation = [1, 0, 2]
  %v2 = memref.subview %qkv[2, 0, 0, 0] [1, 5, 4, 6] [1, 1, 1, 1]
    : memref<3x5x4x6xf32> to memref<1x5x4x6xf32, strided<[120, 24, 6, 1], offset: 240>>
  %c2 = memref.collapse_shape %v2 [[0, 1], [2, 3]]
    : memref<1x5x4x6xf32, strided<[120, 24, 6, 1], offset: 240>> into memref<5x24xf32, strided<[24, 1], offset: 240>>
  %h2 = memref.expand_shape %c2 [[0], [1, 2]] output_shape [5, 8, 3]
    : memref<5x24xf32, strided<[24, 1], offset: 240>> into memref<5x8x3xf32, strided<[24, 3, 1], offset: 240>>
  %r2 = memref.alloc() : memref<8x5x3xf32>
  linalg.transpose ins(%h2 : memref<5x8x3xf32, strided<[24, 3, 1], offset: 240>>) outs(%r2 : memref<8x5x3xf32>) permutation = [1, 0, 2]
  linalg.mul ins(%r0, %r1 : memref<8x5x3xf32>, memref<8x5x3xf32>) outs(%r0 : memref<8x5x3xf32>)
  linalg.add ins(%r0, %r2 : memref<8x5x3xf32>, memref<8x5x3xf32>) outs(%r0 : memref<8x5x3xf32>)
  memref.copy %r0, %out : memref<8x5x3xf32> to memref<8x5x3xf32>
  memref.dealloc %r2 : memref<8x5x3xf32>
  memref.dealloc %r1 : memref<8x5x3xf32>
  memref.dealloc %r0 : memref<8x5x3xf32>
  memref.dealloc %p : memref<3x5x4x1x6xf32>
  memref.dealloc %m : memref<5x4x18xf32>
  memref.dealloc %w : memref<5x6x18xf32>
  memref.dealloc %t : memref<5x4x6xf32>
  memref.dealloc %a : memref<4x5x6xf32>
  return
}
