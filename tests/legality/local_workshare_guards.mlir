module {
  func.func @local_guards(%a: memref<?x?xf32, strided<[?, ?], offset: ?>>,
                         %b: memref<?x?xf32, strided<[?, ?], offset: ?>>,
                         %n: index, %m: index) {
    %one = arith.constant 0.125 : f32
    affine.for %i = 0 to %n {
      affine.for %j = 0 to %m {
        %old = affine.load %a[%i, %j] : memref<?x?xf32, strided<[?, ?], offset: ?>>
        %next = arith.addf %old, %one : f32
        affine.store %next, %b[%i, %j] : memref<?x?xf32, strided<[?, ?], offset: ?>>
      }
    }
    return
  }
}
