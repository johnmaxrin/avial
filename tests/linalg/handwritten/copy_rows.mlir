// REQUIRES: tier1, mpi
// DHIR-CATEGORY: memref.copy of the rows a node uses
// Each node doubles its rows of the input, copies them into a padded buffer and
// blurs that along the rows, which needs no others (in @blur_rows), or along
// the columns, for which every node needs all rows (in @blur_columns).
// RUN: %run_mpi %s --driver %S/copy_rows_driver.c --np 2
// RUN: %run_mpi %s --driver %S/copy_rows_driver.c --np 4

#blur_rows = {
  indexing_maps = [affine_map<(i, j, k) -> (i, j + k)>,
                   affine_map<(i, j, k) -> (k)>,
                   affine_map<(i, j, k) -> (i, j)>],
  iterator_types = ["parallel", "parallel", "reduction"]
}
#blur_columns = {
  indexing_maps = [affine_map<(i, j, k) -> (i + k, j)>,
                   affine_map<(i, j, k) -> (k)>,
                   affine_map<(i, j, k) -> (i, j)>],
  iterator_types = ["parallel", "parallel", "reduction"]
}
#double = {
  indexing_maps = [affine_map<(i, j) -> (i, j)>,
                   affine_map<(i, j) -> (i, j)>],
  iterator_types = ["parallel", "parallel"]
}

func.func @blur_rows(%in: memref<6x8xf32>, %w: memref<3xf32>,
                     %out: memref<6x8xf32>) {
  %zero = arith.constant 0.0 : f32
  %doubled = memref.alloc() : memref<6x8xf32>
  linalg.generic #double ins(%in : memref<6x8xf32>)
      outs(%doubled : memref<6x8xf32>) {
  ^bb0(%x: f32, %y: f32):
    %sum = arith.addf %x, %x : f32
    linalg.yield %sum : f32
  }
  %pad = memref.alloc() : memref<6x10xf32>
  linalg.fill ins(%zero : f32) outs(%pad : memref<6x10xf32>)
  %inside = memref.subview %pad[0, 1] [6, 8] [1, 1]
    : memref<6x10xf32> to memref<6x8xf32, strided<[10, 1], offset: 1>>
  memref.copy %doubled, %inside
    : memref<6x8xf32> to memref<6x8xf32, strided<[10, 1], offset: 1>>
  linalg.fill ins(%zero : f32) outs(%out : memref<6x8xf32>)
  linalg.generic #blur_rows ins(%pad, %w : memref<6x10xf32>, memref<3xf32>)
      outs(%out : memref<6x8xf32>) {
  ^bb0(%x: f32, %weight: f32, %y: f32):
    %product = arith.mulf %x, %weight : f32
    %sum = arith.addf %y, %product : f32
    linalg.yield %sum : f32
  }
  return
}

func.func @blur_columns(%in: memref<6x8xf32>, %w: memref<3xf32>,
                        %out: memref<6x8xf32>) {
  %zero = arith.constant 0.0 : f32
  %doubled = memref.alloc() : memref<6x8xf32>
  linalg.generic #double ins(%in : memref<6x8xf32>)
      outs(%doubled : memref<6x8xf32>) {
  ^bb0(%x: f32, %y: f32):
    %sum = arith.addf %x, %x : f32
    linalg.yield %sum : f32
  }
  %pad = memref.alloc() : memref<8x8xf32>
  linalg.fill ins(%zero : f32) outs(%pad : memref<8x8xf32>)
  %inside = memref.subview %pad[1, 0] [6, 8] [1, 1]
    : memref<8x8xf32> to memref<6x8xf32, strided<[8, 1], offset: 8>>
  memref.copy %doubled, %inside
    : memref<6x8xf32> to memref<6x8xf32, strided<[8, 1], offset: 8>>
  linalg.fill ins(%zero : f32) outs(%out : memref<6x8xf32>)
  linalg.generic #blur_columns ins(%pad, %w : memref<8x8xf32>, memref<3xf32>)
      outs(%out : memref<6x8xf32>) {
  ^bb0(%x: f32, %weight: f32, %y: f32):
    %product = arith.mulf %x, %weight : f32
    %sum = arith.addf %y, %product : f32
    linalg.yield %sum : f32
  }
  return
}
