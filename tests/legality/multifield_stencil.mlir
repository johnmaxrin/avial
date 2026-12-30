module {
  func.func @multifield_stencil(%outA: memref<?x4xf32>, %outC: memref<?x4xf32>, %n: index, %steps: index) {
    %a = memref.alloc(%n) : memref<?x4xf32>
    %c = memref.alloc(%n) : memref<?x4xf32>
    %b = memref.alloc(%n) : memref<?x4xf32>
    %d = memref.alloc(%n) : memref<?x4xf32>
    memref.copy %outA, %a : memref<?x4xf32> to memref<?x4xf32>
    memref.copy %outC, %c : memref<?x4xf32> to memref<?x4xf32>
    memref.copy %outA, %b : memref<?x4xf32> to memref<?x4xf32>
    memref.copy %outC, %d : memref<?x4xf32> to memref<?x4xf32>
    %eighth = arith.constant 0.125 : f32
    %quarter = arith.constant 0.25 : f32
    %half = arith.constant 0.5 : f32
    affine.for %t = 0 to %steps {
      affine.for %i = 1 to affine_map<(d0) -> (d0 - 1)>(%n) {
        affine.for %j = 0 to 4 {
          %al = affine.load %a[%i - 1, %j] : memref<?x4xf32>
          %am = affine.load %a[%i, %j] : memref<?x4xf32>
          %ar = affine.load %a[%i + 1, %j] : memref<?x4xf32>
          %cl = affine.load %c[%i - 1, %j] : memref<?x4xf32>
          %cm = affine.load %c[%i, %j] : memref<?x4xf32>
          %sum0 = arith.addf %al, %am : f32
          %sum1 = arith.addf %sum0, %ar : f32
          %x = arith.mulf %sum1, %eighth : f32
          %y = arith.mulf %cl, %quarter : f32
          %nextA = arith.addf %x, %y : f32
          %z = arith.mulf %cm, %half : f32
          %w = arith.mulf %ar, %eighth : f32
          %nextC = arith.addf %z, %w : f32
          affine.store %nextA, %b[%i, %j] : memref<?x4xf32>
          affine.store %nextC, %d[%i, %j] : memref<?x4xf32>
        }
      }
      affine.for %i = 1 to affine_map<(d0) -> (d0 - 1)>(%n) {
        affine.for %j = 0 to 4 {
          %nextA = affine.load %b[%i, %j] : memref<?x4xf32>
          %nextC = affine.load %d[%i, %j] : memref<?x4xf32>
          affine.store %nextA, %a[%i, %j] : memref<?x4xf32>
          affine.store %nextC, %c[%i, %j] : memref<?x4xf32>
        }
      }
    }
    memref.copy %a, %outA : memref<?x4xf32> to memref<?x4xf32>
    memref.copy %c, %outC : memref<?x4xf32> to memref<?x4xf32>
    memref.dealloc %a : memref<?x4xf32>
    memref.dealloc %c : memref<?x4xf32>
    memref.dealloc %b : memref<?x4xf32>
    memref.dealloc %d : memref<?x4xf32>
    return
  }
}
