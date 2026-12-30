// REQUIRES: tier0
// DHIR-CATEGORY: partition-check
// Exact chunking, unpartitioned fallbacks, broadcast flags and pure-init skipping.
// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --distribute-min-work=0 | FileCheck %s

// CHECK-LABEL: func.func @matmul_fill
// CHECK-NOT: "dhir.task"
// CHECK: scf.for
// CHECK: memref.subview %arg2[0, 0] [2, 4] [1, 1]
// CHECK: outRanges = array<i64: 0, 2>
// CHECK: partitioned = true
// CHECK: memref.subview %arg2[2, 0] [1, 4] [1, 1]
// CHECK: outRanges = array<i64: 2, 3>
// CHECK: partitioned = true
// CHECK: memref.subview %arg2[3, 0] [1, 4] [1, 1]
// CHECK: outRanges = array<i64: 3, 4>
// CHECK: partitioned = true
// CHECK: memref.subview %arg2[4, 0] [1, 4] [1, 1]
// CHECK: outRanges = array<i64: 4, 5>
// CHECK: partitioned = true
// CHECK-NOT: "dhir.task"
func.func @matmul_fill(%a: memref<5x3xf32>, %b: memref<3x4xf32>, %c: memref<5x4xf32>) {
  %zero = arith.constant 0.0 : f32
  linalg.fill ins(%zero : f32) outs(%c : memref<5x4xf32>)
  linalg.matmul ins(%a, %b : memref<5x3xf32>, memref<3x4xf32>) outs(%c : memref<5x4xf32>)
  return
}

// CHECK-LABEL: func.func @conv2d_n5
// CHECK: outRanges = array<i64: 0, 2>
// CHECK-SAME: "node_id" = "node0"
// CHECK: outRanges = array<i64: 2, 3>
// CHECK-SAME: "node_id" = "node1"
// CHECK: outRanges = array<i64: 3, 4>
// CHECK-SAME: "node_id" = "node2"
// CHECK: outRanges = array<i64: 4, 5>
// CHECK-SAME: "node_id" = "node3"
// CHECK-NOT: "dhir.task"
func.func @conv2d_n5(%in: memref<5x3x8x8xf32>, %w: memref<4x3x3x3xf32>, %out: memref<5x4x6x6xf32>) {
  linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
    ins(%in, %w : memref<5x3x8x8xf32>, memref<4x3x3x3xf32>)
    outs(%out : memref<5x4x6x6xf32>)
  return
}

// CHECK-LABEL: func.func @pool2d_n5
// CHECK: outRanges = array<i64: 0, 2>
// CHECK-SAME: "node_id" = "node0"
// CHECK: outRanges = array<i64: 2, 3>
// CHECK-SAME: "node_id" = "node1"
// CHECK: outRanges = array<i64: 3, 4>
// CHECK-SAME: "node_id" = "node2"
// CHECK: outRanges = array<i64: 4, 5>
// CHECK-SAME: "node_id" = "node3"
// CHECK-NOT: "dhir.task"
func.func @pool2d_n5(%in: memref<5x4x8x8xf32>, %window: memref<3x3xf32>, %out: memref<5x4x3x3xf32>) {
  linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>}
    ins(%in, %window : memref<5x4x8x8xf32>, memref<3x3xf32>)
    outs(%out : memref<5x4x3x3xf32>)
  return
}

// CHECK-LABEL: func.func @small_n2
// CHECK: outRanges = array<i64: 0, 1>
// CHECK: outRanges = array<i64: 1, 2>
// CHECK-NOT: "dhir.task"
func.func @small_n2(%a: memref<2x3xf32>, %b: memref<3x4xf32>, %c: memref<2x4xf32>) {
  linalg.matmul ins(%a, %b : memref<2x3xf32>, memref<3x4xf32>) outs(%c : memref<2x4xf32>)
  return
}

// CHECK-LABEL: func.func @unpart_dynamic
// CHECK: "dhir.task"
// CHECK: name = "unpartitioned"
// CHECK-SAME: partitioned = false
// CHECK-NOT: "dhir.task"
func.func @unpart_dynamic(%a: memref<?x4xf32>, %b: memref<?x4xf32>) {
  linalg.add ins(%a, %a : memref<?x4xf32>, memref<?x4xf32>) outs(%b : memref<?x4xf32>)
  return
}

// A single sum cannot be split over the nodes.
// CHECK-LABEL: func.func @unpart_reduction
// CHECK: "dhir.task"
// CHECK: name = "unpartitioned"
// CHECK-SAME: partitioned = false
// CHECK-NOT: "dhir.task"
func.func @unpart_reduction(%in: memref<4x4xf32>, %out: memref<f32>) {
  linalg.reduce { arith.addf } ins(%in : memref<4x4xf32>) outs(%out : memref<f32>) dimensions = [0, 1]
  return
}

#id = affine_map<(i, j) -> (i, j)>
#map_out = affine_map<(i, j) -> (j)>
// Each node sums some of the columns.
// CHECK-LABEL: func.func @column_sums
// CHECK: memref.subview %arg0[0, 0] [4, 1] [1, 1]
// CHECK-COUNT-4: partitioned = true
// CHECK-NOT: "dhir.task"
func.func @column_sums(%in: memref<4x4xf32>, %out: memref<4xf32>) {
  linalg.generic {indexing_maps = [#id, #map_out], iterator_types = ["reduction", "parallel"]}
      ins(%in : memref<4x4xf32>) outs(%out : memref<4xf32>) {
  ^bb0(%x: f32, %acc: f32):
    %s = arith.addf %x, %acc : f32
    linalg.yield %s : f32
  }
  return
}

#map_tr = affine_map<(i, j) -> (j, i)>
// CHECK-LABEL: func.func @transpose_map
// CHECK: memref.subview %arg0[0, 0] [4, 1] [1, 1]
// CHECK-COUNT-4: partitioned = true
// CHECK-NOT: "dhir.task"
func.func @transpose_map(%in: memref<4x4xf32>, %out: memref<4x4xf32>) {
  linalg.generic {indexing_maps = [#id, #map_tr], iterator_types = ["parallel", "parallel"]}
      ins(%in : memref<4x4xf32>) outs(%out : memref<4x4xf32>) {
  ^bb0(%x: f32, %y: f32):
    linalg.yield %x : f32
  }
  return
}

// CHECK-LABEL: func.func @zero_input_read_init
// CHECK-COUNT-4: partitioned = true
// CHECK-NOT: "dhir.task"
func.func @zero_input_read_init(%out: memref<5x4xf32>) {
  %c1 = arith.constant 1.0 : f32
  linalg.generic {indexing_maps = [#id], iterator_types = ["parallel", "parallel"]}
      outs(%out : memref<5x4xf32>) {
  ^bb0(%y: f32):
    %inc = arith.addf %y, %c1 : f32
    linalg.yield %inc : f32
  }
  return
}

// CHECK-LABEL: func.func @bcast_rhs
// CHECK-COUNT-4: localOutputs = array<i64: 0>,{{.*}} needBroadcast = false
// CHECK-COUNT-4: needBroadcast = false
// CHECK-NOT: "dhir.task"
func.func @bcast_rhs(%a: memref<5x3xf32>, %b: memref<3x4xf32>, %t: memref<5x4xf32>,
                     %x: memref<8x5xf32>, %out: memref<8x4xf32>) {
  linalg.matmul ins(%a, %b : memref<5x3xf32>, memref<3x4xf32>) outs(%t : memref<5x4xf32>)
  linalg.matmul ins(%x, %t : memref<8x5xf32>, memref<5x4xf32>) outs(%out : memref<8x4xf32>)
  return
}

// CHECK-LABEL: func.func @linalg_index
// CHECK: outRanges = array<i64: 0, 2>
// CHECK-SAME: "node_id" = "node0"
// CHECK: outRanges = array<i64: 2, 3>
// CHECK-SAME: "node_id" = "node1"
// CHECK: arith.addi {{.*}} %c2
// CHECK: outRanges = array<i64: 3, 4>
// CHECK-SAME: "node_id" = "node2"
// CHECK: arith.addi {{.*}} %c3
// CHECK: outRanges = array<i64: 4, 5>
// CHECK-SAME: "node_id" = "node3"
// CHECK: arith.addi {{.*}} %c4
// CHECK-NOT: "dhir.task"
func.func @linalg_index(%in: memref<5x4xf32>, %out: memref<5x4xf32>) {
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%in : memref<5x4xf32>) outs(%out : memref<5x4xf32>) {
  ^bb0(%x: f32, %y: f32):
    %i = linalg.index 0 : index
    %i32 = arith.index_cast %i : index to i32
    %f = arith.sitofp %i32 : i32 to f32
    %s = arith.addf %x, %f : f32
    linalg.yield %s : f32
  }
  return
}

// CHECK-LABEL: func.func @math_exp
// CHECK: outRanges = array<i64: 0, 2>
// CHECK-SAME: "node_id" = "node0"
// CHECK: math.exp
// CHECK: outRanges = array<i64: 2, 3>
// CHECK-SAME: "node_id" = "node1"
// CHECK: math.exp
// CHECK: outRanges = array<i64: 3, 4>
// CHECK-SAME: "node_id" = "node2"
// CHECK: math.exp
// CHECK: outRanges = array<i64: 4, 5>
// CHECK-SAME: "node_id" = "node3"
// CHECK: math.exp
// CHECK-NOT: "dhir.task"
func.func @math_exp(%in: memref<5x4xf32>, %out: memref<5x4xf32>) {
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%in : memref<5x4xf32>) outs(%out : memref<5x4xf32>) {
  ^bb0(%x: f32, %y: f32):
    %e = math.exp %x : f32
    linalg.yield %e : f32
  }
  return
}

// CHECK-LABEL: func.func @iter_arg_bcast
// CHECK-COUNT-4: localOutputs = array<i64: 0>,{{.*}} needBroadcast = false
// CHECK-NOT: "dhir.task"
func.func @iter_arg_bcast(%a: memref<5x4xf32>, %t: memref<5x4xf32>, %out: memref<5x4xf32>) {
  linalg.add ins(%a, %a : memref<5x4xf32>, memref<5x4xf32>) outs(%t : memref<5x4xf32>)
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c0_f = arith.constant 0.0 : f32
  %sel = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %t) -> (memref<5x4xf32>) {
    %v = memref.load %acc[%c0, %c0] : memref<5x4xf32>
    %s = arith.addf %v, %c0_f : f32
    memref.store %s, %out[%i, %c0] : memref<5x4xf32>
    scf.yield %acc : memref<5x4xf32>
  }
  return
}

// A generic body that loads the producer's buffer is not pure-init, and the producer broadcasts.
// CHECK-LABEL: func.func @captured_read_bcast
// CHECK-COUNT-4: localOutputs = array<i64: 0>,{{.*}} needBroadcast = false
// CHECK-NOT: needBroadcast = true
// CHECK: memref.load %arg1
func.func @captured_read_bcast(%a: memref<5x4xf32>, %t: memref<5x4xf32>, %r: memref<5x4xf32>,
                               %o: memref<5x4xf32>) {
  linalg.add ins(%a, %a : memref<5x4xf32>, memref<5x4xf32>) outs(%t : memref<5x4xf32>)
  linalg.generic {indexing_maps = [#id], iterator_types = ["parallel", "parallel"]}
      outs(%r : memref<5x4xf32>) {
  ^bb0(%y: f32):
    %i = linalg.index 0 : index
    %j = linalg.index 1 : index
    %c4 = arith.constant 4 : index
    %ri = arith.subi %c4, %i : index
    %v = memref.load %t[%ri, %j] : memref<5x4xf32>
    linalg.yield %v : f32
  }
  linalg.add ins(%r, %r : memref<5x4xf32>, memref<5x4xf32>) outs(%o : memref<5x4xf32>)
  return
}

// In a loop, the consumer of %t comes first and reads the previous iteration's %t.
// CHECK-LABEL: func.func @loop_carried_bcast
// CHECK-COUNT-4: needBroadcast = false
// CHECK-COUNT-4: localOutputs = array<i64: 0>,{{.*}} needBroadcast = false
// CHECK-NOT: "dhir.task"
func.func @loop_carried_bcast(%a: memref<5x3xf32>, %b: memref<3x4xf32>, %t: memref<5x4xf32>,
                              %x: memref<5x5xf32>, %y: memref<5x4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  scf.for %i = %c0 to %c3 step %c1 {
    linalg.matmul ins(%x, %t : memref<5x5xf32>, memref<5x4xf32>) outs(%y : memref<5x4xf32>)
    linalg.matmul ins(%a, %b : memref<5x3xf32>, memref<3x4xf32>) outs(%t : memref<5x4xf32>)
  }
  return
}
