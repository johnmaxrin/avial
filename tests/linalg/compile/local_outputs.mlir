// REQUIRES: tier0
// DHIR-CATEGORY: linalg-partitioning (which nodes need what an op writes)
// The rows that a node wrote stay there if every later reader on that node reads only those. Before, an output
// that anything read later was gathered on node 0, even if each node read only its own rows.
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s --implicit-check-not="call @dhir_comm" --implicit-check-not="mpi.{{send|recv}}"

// Every op reads its own rows of the last one's output: only the result is gathered.
// CHECK-LABEL: func.func @chain(
// CHECK-COUNT-12: scf.if
// CHECK:         call @dhir_comm_gather(
func.func @chain(%a: memref<8x4xf32> {dhir.replicated}, %out: memref<8x4xf32> {dhir.replicated}) {
  %t = memref.alloc() : memref<8x4xf32>
  %u = memref.alloc() : memref<8x4xf32>
  linalg.add ins(%a, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%t : memref<8x4xf32>)
  linalg.mul ins(%t, %t : memref<8x4xf32>, memref<8x4xf32>) outs(%u : memref<8x4xf32>)
  linalg.add ins(%u, %t : memref<8x4xf32>, memref<8x4xf32>) outs(%out : memref<8x4xf32>)
  memref.dealloc %t : memref<8x4xf32>
  memref.dealloc %u : memref<8x4xf32>
  return
}

// The same through a view that merges dimensions, and in place.
// CHECK-LABEL: func.func @reshaped(
// CHECK:         call @dhir_comm_gather(
func.func @reshaped(%a: memref<8x4x3xf32> {dhir.replicated}, %out: memref<8x12xf32> {dhir.replicated}) {
  %t = memref.alloc() : memref<8x4x3xf32>
  linalg.add ins(%a, %a : memref<8x4x3xf32>, memref<8x4x3xf32>) outs(%t : memref<8x4x3xf32>)
  linalg.mul ins(%t, %a : memref<8x4x3xf32>, memref<8x4x3xf32>) outs(%t : memref<8x4x3xf32>)
  %v = memref.collapse_shape %t [[0], [1, 2]] : memref<8x4x3xf32> into memref<8x12xf32>
  linalg.add ins(%v, %v : memref<8x12xf32>, memref<8x12xf32>) outs(%out : memref<8x12xf32>)
  memref.dealloc %t : memref<8x4x3xf32>
  return
}

// The sum of all elements is one task on node 0, which needs all rows.
// CHECK-LABEL: func.func @unsplit_reader(
// CHECK:         call @dhir_comm_gather(
func.func @unsplit_reader(%a: memref<8xf32> {dhir.replicated}, %sum: memref<f32>) {
  %t = memref.alloc() : memref<8xf32>
  linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%t : memref<8xf32>)
  linalg.reduce { arith.addf } ins(%t : memref<8xf32>) outs(%sum : memref<f32>) dimensions = [0]
  memref.dealloc %t : memref<8xf32>
  return
}

// Every node loads an element, so every node needs all rows.
// CHECK-LABEL: func.func @host_reader(
// CHECK:         call @dhir_comm_allgather(
// CHECK:         memref.load
func.func @host_reader(%a: memref<8xf32> {dhir.replicated}, %first: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  %c7 = arith.constant 7 : index
  %t = memref.alloc() : memref<8xf32>
  linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%t : memref<8xf32>)
  %x = memref.load %t[%c7] : memref<8xf32>
  memref.store %x, %first[%c0] : memref<1xf32>
  memref.dealloc %t : memref<8xf32>
  return
}

// The next iteration reads the rows that the last one wrote on the same node.
// CHECK-LABEL: func.func @in_loop(
// CHECK:         scf.for
// CHECK:         memref.dealloc
func.func @in_loop(%a: memref<8x4xf32> {dhir.replicated}) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %t = memref.alloc() : memref<8x4xf32>
  %zero = arith.constant 0.0 : f32
  linalg.fill ins(%zero : f32) outs(%t : memref<8x4xf32>)
  scf.for %i = %c0 to %c3 step %c1 {
    linalg.mul ins(%t, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%t : memref<8x4xf32>)
  }
  memref.dealloc %t : memref<8x4xf32>
  return
}

// The first op of the next iteration reads all of %t on every node, before the second writes it again.
// CHECK-LABEL: func.func @next_iteration_reads_all(
// CHECK:         scf.for
// CHECK:         call @dhir_comm_allgather(
// CHECK:         memref.dealloc
func.func @next_iteration_reads_all(%m: memref<8x8xf32> {dhir.replicated}, %b: memref<8x4xf32> {dhir.replicated}) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %t = memref.alloc() : memref<8x4xf32>
  %u = memref.alloc() : memref<8x4xf32>
  %zero = arith.constant 0.0 : f32
  linalg.fill ins(%zero : f32) outs(%t : memref<8x4xf32>)
  linalg.fill ins(%zero : f32) outs(%u : memref<8x4xf32>)
  scf.for %i = %c0 to %c3 step %c1 {
    linalg.matmul ins(%m, %t : memref<8x8xf32>, memref<8x4xf32>) outs(%u : memref<8x4xf32>)
    linalg.add ins(%u, %b : memref<8x4xf32>, memref<8x4xf32>) outs(%t : memref<8x4xf32>)
  }
  memref.dealloc %t : memref<8x4xf32>
  memref.dealloc %u : memref<8x4xf32>
  return
}

// 5 rows and 8 rows: the nodes' rows of %t are not those they read.
// CHECK-LABEL: func.func @other_rows(
// CHECK:         call @dhir_comm_allgather(
// CHECK:         call @dhir_comm_gather(
func.func @other_rows(%a: memref<8x4xf32> {dhir.replicated}, %b: memref<5x4xf32> {dhir.replicated}, %out: memref<5x4xf32> {dhir.replicated}) {
  %t = memref.alloc() : memref<8x4xf32>
  linalg.add ins(%a, %a : memref<8x4xf32>, memref<8x4xf32>) outs(%t : memref<8x4xf32>)
  %v = memref.subview %t[3, 0] [5, 4] [1, 1] : memref<8x4xf32> to memref<5x4xf32, strided<[4, 1], offset: 12>>
  linalg.add ins(%v, %b : memref<5x4xf32, strided<[4, 1], offset: 12>>, memref<5x4xf32>) outs(%out : memref<5x4xf32>)
  memref.dealloc %t : memref<8x4xf32>
  return
}

// The callee may read all of its argument.
// CHECK-LABEL: func.func @passed_to_call(
// CHECK:         call @dhir_comm_allgather(
// CHECK:         call @use(
func.func private @use(memref<8xf32>)
func.func @passed_to_call(%a: memref<8xf32> {dhir.replicated}) {
  %t = memref.alloc() : memref<8xf32>
  linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%t : memref<8xf32>)
  func.call @use(%t) : (memref<8xf32>) -> ()
  memref.dealloc %t : memref<8xf32>
  return
}

// Two outputs: the matmul reads all of the second on every node, and the caller needs the first on node 0 only. Before,
// both went to every node.
#in = affine_map<(i, j) -> (i, j)>
// CHECK-LABEL: func.func @mixed(
// CHECK:         memref.extract_aligned_pointer_as_index %{{.*}} : memref<8x4xf32
// CHECK:         call @dhir_comm_gather(
// CHECK:         memref.extract_aligned_pointer_as_index %{{.*}} : memref<8x4xf32
// CHECK:         call @dhir_comm_allgather(
// CHECK:         call @dhir_comm_gather(
func.func @mixed(%a: memref<8x4xf32> {dhir.replicated}, %m: memref<8x8xf32> {dhir.replicated}, %twice: memref<8x4xf32>, %out: memref<8x4xf32> {dhir.replicated}) {
  %t = memref.alloc() : memref<8x4xf32>
  linalg.generic {indexing_maps = [#in, #in, #in], iterator_types = ["parallel", "parallel"]}
      ins(%a : memref<8x4xf32>) outs(%twice, %t : memref<8x4xf32>, memref<8x4xf32>) {
  ^bb0(%x: f32, %o0: f32, %o1: f32):
    %d = arith.addf %x, %x : f32
    %s = arith.mulf %x, %x : f32
    linalg.yield %d, %s : f32, f32
  }
  linalg.matmul ins(%m, %t : memref<8x8xf32>, memref<8x4xf32>) outs(%out : memref<8x4xf32>)
  memref.dealloc %t : memref<8x4xf32>
  return
}
