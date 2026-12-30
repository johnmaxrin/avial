// Splitting these stores reverses a WAW dependence: iteration i's second
// store precedes iteration i+1's first store in the original program.
module {
  func.func @fission_dependence(%a: memref<?xi32>, %n: index) {
    affine.for %i = 0 to %n {
      %value = arith.index_cast %i : index to i32
      affine.store %value, %a[%i] : memref<?xi32>
      affine.store %value, %a[%i + 1] : memref<?xi32>
    }
    return
  }
}
