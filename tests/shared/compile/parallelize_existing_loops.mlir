// REQUIRES: tier0
// DHIR-CATEGORY: parallel-outer
// The scf.parallel loops that a task has already become scf.for if they do too little work to gain from threads. What may
// be large at run time counts as large.
// RUN: %dhir_opt %s --dhir-parallelize-tasks | FileCheck %s
// With parallel-loops=false, all of them do but those with reductions.
// RUN: %dhir_opt %s --dhir-parallelize-tasks=parallel-loops=false | FileCheck %s --check-prefix=OFF

// OFF-NOT:   scf.parallel
// OFF-LABEL: func.func @reduction(
// OFF:         scf.parallel
// OFF-NOT:     scf.parallel

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>

// 4 stores.
// CHECK-LABEL: func.func @small(
// CHECK-NOT:     scf.parallel
// CHECK:         scf.for
// CHECK-NOT:     scf.parallel
// CHECK:         return
func.func @small(%a: memref<1000000xf32>, %b: memref<1000000xf32>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c100000 = arith.constant 100000 : index
  %true = arith.constant true
  %f = arith.constant 1.0 : f32
  %ref = "dhir.task"(%a, %b) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, outRanges = array<i64: 0, 1000000>, target = #node0, partitioned = false}> ({
    scf.parallel (%i) = (%c0) to (%c4) step (%c1) {
      memref.store %f, %b[%i] : memref<1000000xf32>
      scf.reduce
    }
    "dhir.yield"() : () -> ()
  }) : (memref<1000000xf32>, memref<1000000xf32>) -> !dhir.taskref
  return
}

// Before, the inner loop stayed parallel, and started its threads 4 times.
// CHECK-LABEL: func.func @nested(
// CHECK-NOT:     scf.parallel
// CHECK:         scf.for
// CHECK-NOT:     scf.parallel
// CHECK:         return
func.func @nested(%a: memref<1000000xf32>, %b: memref<1000000xf32>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c100000 = arith.constant 100000 : index
  %true = arith.constant true
  %f = arith.constant 1.0 : f32
  %ref = "dhir.task"(%a, %b) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, outRanges = array<i64: 0, 1000000>, target = #node0, partitioned = false}> ({
    scf.parallel (%i) = (%c0) to (%c4) step (%c1) {
      scf.parallel (%j) = (%c0) to (%c4) step (%c1) {
        memref.store %f, %b[%j] : memref<1000000xf32>
        scf.reduce
      }
      scf.reduce
    }
    "dhir.yield"() : () -> ()
  }) : (memref<1000000xf32>, memref<1000000xf32>) -> !dhir.taskref
  return
}

// 400000 stores.
// CHECK-LABEL: func.func @large_inside(
// CHECK:         scf.parallel
// CHECK:         return
func.func @large_inside(%a: memref<1000000xf32>, %b: memref<1000000xf32>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c100000 = arith.constant 100000 : index
  %true = arith.constant true
  %f = arith.constant 1.0 : f32
  %ref = "dhir.task"(%a, %b) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, outRanges = array<i64: 0, 1000000>, target = #node0, partitioned = false}> ({
    scf.parallel (%i) = (%c0) to (%c4) step (%c1) {
      scf.for %j = %c0 to %c100000 step %c1 {
        memref.store %f, %b[%j] : memref<1000000xf32>
      }
      scf.reduce
    }
    "dhir.yield"() : () -> ()
  }) : (memref<1000000xf32>, memref<1000000xf32>) -> !dhir.taskref
  return
}

// A copy counts as a store of each element. Before, it did not count.
// CHECK-LABEL: func.func @copies(
// CHECK:         scf.parallel
// CHECK:         return
func.func @copies(%a: memref<1000000xf32>, %b: memref<1000000xf32>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c100000 = arith.constant 100000 : index
  %true = arith.constant true
  %f = arith.constant 1.0 : f32
  %ref = "dhir.task"(%a, %b) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, outRanges = array<i64: 0, 1000000>, target = #node0, partitioned = false}> ({
    scf.parallel (%i) = (%c0) to (%c4) step (%c1) {
      memref.copy %a, %b : memref<1000000xf32> to memref<1000000xf32>
      scf.reduce
    }
    "dhir.yield"() : () -> ()
  }) : (memref<1000000xf32>, memref<1000000xf32>) -> !dhir.taskref
  return
}

// A branch counts with what is in it.
// CHECK-LABEL: func.func @small_branch(
// CHECK-NOT:     scf.parallel
// CHECK:         scf.for
// CHECK-NOT:     scf.parallel
// CHECK:         return
func.func @small_branch(%a: memref<1000000xf32>, %b: memref<1000000xf32>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c100000 = arith.constant 100000 : index
  %true = arith.constant true
  %f = arith.constant 1.0 : f32
  %ref = "dhir.task"(%a, %b) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, outRanges = array<i64: 0, 1000000>, target = #node0, partitioned = false}> ({
    scf.parallel (%i) = (%c0) to (%c4) step (%c1) {
      scf.if %true {
        memref.store %f, %b[%i] : memref<1000000xf32>
      }
      scf.reduce
    }
    "dhir.yield"() : () -> ()
  }) : (memref<1000000xf32>, memref<1000000xf32>) -> !dhir.taskref
  return
}

// The same with a large loop in it.
// CHECK-LABEL: func.func @large_branch(
// CHECK:         scf.parallel
// CHECK:         return
func.func @large_branch(%a: memref<1000000xf32>, %b: memref<1000000xf32>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c100000 = arith.constant 100000 : index
  %true = arith.constant true
  %f = arith.constant 1.0 : f32
  %ref = "dhir.task"(%a, %b) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, outRanges = array<i64: 0, 1000000>, target = #node0, partitioned = false}> ({
    scf.parallel (%i) = (%c0) to (%c4) step (%c1) {
      scf.if %true {
        scf.for %j = %c0 to %c100000 step %c1 {
          memref.store %f, %b[%j] : memref<1000000xf32>
        }
      }
      scf.reduce
    }
    "dhir.yield"() : () -> ()
  }) : (memref<1000000xf32>, memref<1000000xf32>) -> !dhir.taskref
  return
}

// How often a while loop runs is not known.
// CHECK-LABEL: func.func @while_loop(
// CHECK:         scf.parallel
// CHECK:         return
func.func @while_loop(%a: memref<1000000xf32>, %b: memref<1000000xf32>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c100000 = arith.constant 100000 : index
  %true = arith.constant true
  %f = arith.constant 1.0 : f32
  %ref = "dhir.task"(%a, %b) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, outRanges = array<i64: 0, 1000000>, target = #node0, partitioned = false}> ({
    scf.parallel (%i) = (%c0) to (%c4) step (%c1) {
      scf.while : () -> () {
        scf.condition(%true)
      } do {
        memref.store %f, %b[%i] : memref<1000000xf32>
        scf.yield
      }
      scf.reduce
    }
    "dhir.yield"() : () -> ()
  }) : (memref<1000000xf32>, memref<1000000xf32>) -> !dhir.taskref
  return
}

// Nor with a step from outside.
// CHECK-LABEL: func.func @dynamic_step(
// CHECK:         scf.parallel
// CHECK:         return
func.func @dynamic_step(%a: memref<1000000xf32>, %b: memref<1000000xf32>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c100000 = arith.constant 100000 : index
  %true = arith.constant true
  %f = arith.constant 1.0 : f32
  %ref = "dhir.task"(%a, %b) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, outRanges = array<i64: 0, 1000000>, target = #node0, partitioned = false}> ({
    scf.parallel (%i) = (%c0) to (%c4) step (%n) {
      memref.store %f, %b[%i] : memref<1000000xf32>
      scf.reduce
    }
    "dhir.yield"() : () -> ()
  }) : (memref<1000000xf32>, memref<1000000xf32>) -> !dhir.taskref
  return
}

// Nor what a function does.
// CHECK-LABEL: func.func @call(
// CHECK:         scf.parallel
// CHECK:         return
func.func @call(%a: memref<1000000xf32>, %b: memref<1000000xf32>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c100000 = arith.constant 100000 : index
  %true = arith.constant true
  %f = arith.constant 1.0 : f32
  %ref = "dhir.task"(%a, %b) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, outRanges = array<i64: 0, 1000000>, target = #node0, partitioned = false}> ({
    scf.parallel (%i) = (%c0) to (%c4) step (%c1) {
      func.call @f() : () -> ()
      scf.reduce
    }
    "dhir.yield"() : () -> ()
  }) : (memref<1000000xf32>, memref<1000000xf32>) -> !dhir.taskref
  return
}
func.func private @f()

// A loop with a result is left as it is.
// CHECK-LABEL: func.func @reduction(
// CHECK:         scf.parallel
// CHECK:         return
func.func @reduction(%a: memref<1000000xf32>, %b: memref<1000000xf32>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c100000 = arith.constant 100000 : index
  %true = arith.constant true
  %f = arith.constant 1.0 : f32
  %ref = "dhir.task"(%a, %b) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, outRanges = array<i64: 0, 1000000>, target = #node0, partitioned = false}> ({
    %sum = scf.parallel (%i) = (%c0) to (%c4) step (%c1) init (%f) -> f32 {
      scf.reduce(%f : f32) {
      ^bb0(%x: f32, %y: f32):
        %z = arith.addf %x, %y : f32
        scf.reduce.return %z : f32
      }
    }
    memref.store %sum, %b[%c0] : memref<1000000xf32>
    "dhir.yield"() : () -> ()
  }) : (memref<1000000xf32>, memref<1000000xf32>) -> !dhir.taskref
  return
}
