// Two output columns share a pure contribution, but have independent ordered
// reductions. Slicing and dependence proofs expose two distributed row loops.
module {
  func.func @shared_outputs(%a: memref<?x2xf32>, %n: index) {
    affine.for %i = 0 to %n {
      affine.for %j = 0 to %n {
        %index = arith.addi %i, %j : index
        %integer = arith.index_cast %index : index to i32
        %weight = arith.sitofp %integer : i32 to f32
        %left = affine.load %a[%i, 0] : memref<?x2xf32>
        %sum_left = arith.addf %left, %weight : f32
        affine.store %sum_left, %a[%i, 0] : memref<?x2xf32>
        %right = affine.load %a[%j, 1] : memref<?x2xf32>
        %sum_right = arith.addf %right, %weight : f32
        affine.store %sum_right, %a[%j, 1] : memref<?x2xf32>
      }
    }
    return
  }
}
