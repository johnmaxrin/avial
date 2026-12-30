module {
  func.func @weighted_histogram(%weights: memref<?xi32>, %hist: memref<?xi32>, %n: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    scf.for %i = %c0 to %n step %c1 {
      %bin = arith.remui %i, %c4 : index
      %weight = memref.load %weights[%i] : memref<?xi32>
      %old = memref.load %hist[%bin] : memref<?xi32>
      %sum = arith.addi %old, %weight : i32
      memref.store %sum, %hist[%bin] : memref<?xi32>
    }
    return
  }
}
