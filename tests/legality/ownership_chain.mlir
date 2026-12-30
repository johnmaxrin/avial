// Earlier replicated reads must not veto retention of a later version.
// The observable result includes untouched prefix/suffix elements.
module {
  func.func @ownership_chain(%a: memref<?xf32>, %n: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %two = arith.constant 2.0 : f32
    %bias = memref.load %a[%c0] : memref<?xf32>
    scf.for %i = %c1 to %n step %c1 {
      %v = memref.load %a[%i] : memref<?xf32>
      %x = arith.addf %v, %bias : f32
      memref.store %x, %a[%i] : memref<?xf32>
    }
    scf.for %i = %c1 to %n step %c1 {
      %v = memref.load %a[%i] : memref<?xf32>
      %x = arith.mulf %v, %two : f32
      memref.store %x, %a[%i] : memref<?xf32>
    }
    scf.for %i = %c1 to %n step %c1 {
      %v = memref.load %a[%i] : memref<?xf32>
      %x = arith.addf %v, %bias : f32
      memref.store %x, %a[%i] : memref<?xf32>
    }
    return
  }
}
