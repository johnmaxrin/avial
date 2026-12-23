// n+4 and (n+2)+2 describe the same iteration range. The shard calculation
// wraps both in max/multiply/shift expressions that must preserve the proof.
module {
  func.func @range_chain(%a: memref<?xf32>, %b: memref<?xf32>, %n: index, %t: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %one = arith.constant 1.0 : f32
    %two = arith.constant 2.0 : f32
    %end1 = arith.addi %n, %c4 : index
    %tmp = arith.addi %n, %c2 : index
    %end2 = arith.addi %tmp, %c2 : index
    scf.for %r = %c0 to %t step %c1 {
      scf.for %i = %c0 to %end1 step %c1 {
        %v = memref.load %a[%i] : memref<?xf32>
        %x = arith.addf %v, %one : f32
        memref.store %x, %b[%i] : memref<?xf32>
      }
      scf.for %i = %c0 to %end2 step %c1 {
        %v = memref.load %b[%i] : memref<?xf32>
        %x = arith.mulf %v, %two : f32
        memref.store %x, %a[%i] : memref<?xf32>
      }
    }
    return
  }
}
