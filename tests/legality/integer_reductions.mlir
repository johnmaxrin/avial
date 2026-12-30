module {
  func.func @reduce_addi(%hist: memref<?xi32>, %n: index, %bins: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %one = arith.constant 1 : i32
    %scale = arith.constant 1664525 : i32
    %bias = arith.constant 1013904223 : i32
    scf.for %i = %c0 to %n step %c1 {
      %bin = arith.remui %i, %bins : index
      %raw = arith.index_cast %i : index to i32
      %scaled = arith.muli %raw, %scale : i32
      %offset = arith.addi %scaled, %bias : i32
      %weight = arith.ori %offset, %one : i32
      %old = memref.load %hist[%bin] : memref<?xi32>
      %next = arith.addi %old, %weight : i32
      memref.store %next, %hist[%bin] : memref<?xi32>
    }
    return
  }
  func.func @reduce_muli(%hist: memref<?xi32>, %n: index, %bins: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %one = arith.constant 1 : i32
    %scale = arith.constant 1664525 : i32
    %bias = arith.constant 1013904223 : i32
    scf.for %i = %c0 to %n step %c1 {
      %bin = arith.remui %i, %bins : index
      %raw = arith.index_cast %i : index to i32
      %scaled = arith.muli %raw, %scale : i32
      %offset = arith.addi %scaled, %bias : i32
      %weight = arith.ori %offset, %one : i32
      %old = memref.load %hist[%bin] : memref<?xi32>
      %next = arith.muli %old, %weight : i32
      memref.store %next, %hist[%bin] : memref<?xi32>
    }
    return
  }
  func.func @reduce_minsi(%hist: memref<?xi32>, %n: index, %bins: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %one = arith.constant 1 : i32
    %scale = arith.constant 1664525 : i32
    %bias = arith.constant 1013904223 : i32
    scf.for %i = %c0 to %n step %c1 {
      %bin = arith.remui %i, %bins : index
      %raw = arith.index_cast %i : index to i32
      %scaled = arith.muli %raw, %scale : i32
      %offset = arith.addi %scaled, %bias : i32
      %weight = arith.ori %offset, %one : i32
      %old = memref.load %hist[%bin] : memref<?xi32>
      %next = arith.minsi %old, %weight : i32
      memref.store %next, %hist[%bin] : memref<?xi32>
    }
    return
  }
  func.func @reduce_minui(%hist: memref<?xi32>, %n: index, %bins: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %one = arith.constant 1 : i32
    %scale = arith.constant 1664525 : i32
    %bias = arith.constant 1013904223 : i32
    scf.for %i = %c0 to %n step %c1 {
      %bin = arith.remui %i, %bins : index
      %raw = arith.index_cast %i : index to i32
      %scaled = arith.muli %raw, %scale : i32
      %offset = arith.addi %scaled, %bias : i32
      %weight = arith.ori %offset, %one : i32
      %old = memref.load %hist[%bin] : memref<?xi32>
      %next = arith.minui %old, %weight : i32
      memref.store %next, %hist[%bin] : memref<?xi32>
    }
    return
  }
  func.func @reduce_maxsi(%hist: memref<?xi32>, %n: index, %bins: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %one = arith.constant 1 : i32
    %scale = arith.constant 1664525 : i32
    %bias = arith.constant 1013904223 : i32
    scf.for %i = %c0 to %n step %c1 {
      %bin = arith.remui %i, %bins : index
      %raw = arith.index_cast %i : index to i32
      %scaled = arith.muli %raw, %scale : i32
      %offset = arith.addi %scaled, %bias : i32
      %weight = arith.ori %offset, %one : i32
      %old = memref.load %hist[%bin] : memref<?xi32>
      %next = arith.maxsi %old, %weight : i32
      memref.store %next, %hist[%bin] : memref<?xi32>
    }
    return
  }
  func.func @reduce_maxui(%hist: memref<?xi32>, %n: index, %bins: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %one = arith.constant 1 : i32
    %scale = arith.constant 1664525 : i32
    %bias = arith.constant 1013904223 : i32
    scf.for %i = %c0 to %n step %c1 {
      %bin = arith.remui %i, %bins : index
      %raw = arith.index_cast %i : index to i32
      %scaled = arith.muli %raw, %scale : i32
      %offset = arith.addi %scaled, %bias : i32
      %weight = arith.ori %offset, %one : i32
      %old = memref.load %hist[%bin] : memref<?xi32>
      %next = arith.maxui %old, %weight : i32
      memref.store %next, %hist[%bin] : memref<?xi32>
    }
    return
  }
  func.func @reduce_andi(%hist: memref<?xi32>, %n: index, %bins: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %one = arith.constant 1 : i32
    %scale = arith.constant 1664525 : i32
    %bias = arith.constant 1013904223 : i32
    scf.for %i = %c0 to %n step %c1 {
      %bin = arith.remui %i, %bins : index
      %raw = arith.index_cast %i : index to i32
      %scaled = arith.muli %raw, %scale : i32
      %offset = arith.addi %scaled, %bias : i32
      %weight = arith.ori %offset, %one : i32
      %old = memref.load %hist[%bin] : memref<?xi32>
      %next = arith.andi %old, %weight : i32
      memref.store %next, %hist[%bin] : memref<?xi32>
    }
    return
  }
  func.func @reduce_ori(%hist: memref<?xi32>, %n: index, %bins: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %one = arith.constant 1 : i32
    %scale = arith.constant 1664525 : i32
    %bias = arith.constant 1013904223 : i32
    scf.for %i = %c0 to %n step %c1 {
      %bin = arith.remui %i, %bins : index
      %raw = arith.index_cast %i : index to i32
      %scaled = arith.muli %raw, %scale : i32
      %offset = arith.addi %scaled, %bias : i32
      %weight = arith.ori %offset, %one : i32
      %old = memref.load %hist[%bin] : memref<?xi32>
      %next = arith.ori %old, %weight : i32
      memref.store %next, %hist[%bin] : memref<?xi32>
    }
    return
  }
  func.func @reduce_xori(%hist: memref<?xi32>, %n: index, %bins: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %one = arith.constant 1 : i32
    %scale = arith.constant 1664525 : i32
    %bias = arith.constant 1013904223 : i32
    scf.for %i = %c0 to %n step %c1 {
      %bin = arith.remui %i, %bins : index
      %raw = arith.index_cast %i : index to i32
      %scaled = arith.muli %raw, %scale : i32
      %offset = arith.addi %scaled, %bias : i32
      %weight = arith.ori %offset, %one : i32
      %old = memref.load %hist[%bin] : memref<?xi32>
      %next = arith.xori %old, %weight : i32
      memref.store %next, %hist[%bin] : memref<?xi32>
    }
    return
  }
  // Two algebras share a traversal and have an independent ordinary output.
  func.func @reduce_multi(%out: memref<?xi32>, %n: index, %bins: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %one = arith.constant 1 : i32
    %scale = arith.constant 1664525 : i32
    %bias = arith.constant 1013904223 : i32
    %twobins = arith.addi %bins, %bins : index
    %left = memref.subview %out[0] [%bins] [1] : memref<?xi32> to memref<?xi32, strided<[1]>>
    %right = memref.subview %out[%bins] [%bins] [1] : memref<?xi32> to memref<?xi32, strided<[1], offset: ?>>
    %mapped = memref.subview %out[%twobins] [%n] [1] : memref<?xi32> to memref<?xi32, strided<[1], offset: ?>>
    %a = memref.alloc(%bins) : memref<?xi32>
    %b = memref.alloc(%bins) : memref<?xi32>
    %map = memref.alloc(%n) : memref<?xi32>
    memref.copy %left, %a : memref<?xi32, strided<[1]>> to memref<?xi32>
    memref.copy %right, %b : memref<?xi32, strided<[1], offset: ?>> to memref<?xi32>
    scf.for %i = %c0 to %n step %c1 {
      %bin = arith.remui %i, %bins : index
      %raw = arith.index_cast %i : index to i32
      %scaled = arith.muli %raw, %scale : i32
      %offset = arith.addi %scaled, %bias : i32
      %weight = arith.ori %offset, %one : i32
      %oldA = memref.load %a[%bin] : memref<?xi32>
      %nextA = arith.minsi %oldA, %weight : i32
      memref.store %nextA, %a[%bin] : memref<?xi32>
      %oldB = memref.load %b[%bin] : memref<?xi32>
      %nextB = arith.xori %oldB, %weight : i32
      memref.store %nextB, %b[%bin] : memref<?xi32>
      memref.store %weight, %map[%i] : memref<?xi32>
    }
    memref.copy %a, %left : memref<?xi32> to memref<?xi32, strided<[1]>>
    memref.copy %b, %right : memref<?xi32> to memref<?xi32, strided<[1], offset: ?>>
    memref.copy %map, %mapped : memref<?xi32> to memref<?xi32, strided<[1], offset: ?>>
    memref.dealloc %a : memref<?xi32>
    memref.dealloc %b : memref<?xi32>
    memref.dealloc %map : memref<?xi32>
    return
  }
}
