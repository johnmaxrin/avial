// The contribution sequence deliberately exposes floating-point reassociation.
// Every output cell must see +1e20, -1e20, +3.25, ... in the original order.
module {
  func.func @ordered_band(%a: memref<?x?xf32>, %k: index, %m: index, %n: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %positive = arith.constant 1.0e20 : f32
    %negative = arith.constant -1.0e20 : f32
    %small = arith.constant 3.25 : f32
    affine.for %r = 0 to %k {
      affine.for %i = 0 to %m {
        affine.for %j = 0 to %n {
          %phase = arith.remui %r, %c3 : index
          %is0 = arith.cmpi eq, %phase, %c0 : index
          %is1 = arith.cmpi eq, %phase, %c1 : index
          %tail = arith.select %is1, %negative, %small : f32
          %delta = arith.select %is0, %positive, %tail : f32
          %old = affine.load %a[%i, %j] : memref<?x?xf32>
          %next = arith.addf %old, %delta : f32
          affine.store %next, %a[%i, %j] : memref<?x?xf32>
        }
      }
    }
    return
  }
}
