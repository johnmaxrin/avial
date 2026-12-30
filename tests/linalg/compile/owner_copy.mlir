// REQUIRES: tier0
// DHIR-CATEGORY: linalg-partitioning
// RUN: %dhir_opt %s %configs/system_config_4_cpu.json --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s --implicit-check-not='call @dhir_comm_' --implicit-check-not='mpi.{{send|recv}}'

// Three rows on four nodes. Each active node reads its row both directly
// and through the copy. The idle node has no source bytes to read.
// CHECK-LABEL: func.func @idle_owner(
// CHECK-COUNT-3: memref.copy {{.*}} : memref<1x4xf32{{.*}} to memref<1x4xf32
// CHECK-NOT: memref.copy
// CHECK: call @dhir_comm_gather(
// CHECK: return
func.func @idle_owner(%x: memref<3x4xf32> {dhir.replicated}, %out: memref<3x4xf32>) {
  %a = memref.alloc() : memref<3x4xf32>
  %b = memref.alloc() : memref<3x4xf32>
  linalg.add ins(%x, %x : memref<3x4xf32>, memref<3x4xf32>) outs(%a : memref<3x4xf32>)
  memref.copy %a, %b : memref<3x4xf32> to memref<3x4xf32>
  linalg.mul ins(%a, %b : memref<3x4xf32>, memref<3x4xf32>) outs(%out : memref<3x4xf32>)
  memref.dealloc %b : memref<3x4xf32>
  memref.dealloc %a : memref<3x4xf32>
  return
}

// Each consumer needs columns from every producer's rows.
// CHECK-LABEL: func.func @different_axis(
// CHECK: call @dhir_comm_allgather(
// CHECK: memref.copy {{.*}} : memref<8x4xf32> to memref<8x4xf32>
// CHECK: call @dhir_comm_gather(
// CHECK: return
func.func @different_axis(%x: memref<8x4xf32> {dhir.replicated}, %out: memref<4x8xf32>) {
  %a = memref.alloc() : memref<8x4xf32>
  %b = memref.alloc() : memref<8x4xf32>
  linalg.add ins(%x, %x : memref<8x4xf32>, memref<8x4xf32>) outs(%a : memref<8x4xf32>)
  memref.copy %a, %b : memref<8x4xf32> to memref<8x4xf32>
  linalg.transpose ins(%b : memref<8x4xf32>) outs(%out : memref<4x8xf32>) permutation = [1, 0]
  memref.dealloc %b : memref<8x4xf32>
  memref.dealloc %a : memref<8x4xf32>
  return
}

// Padding on the split axis moves source row 4 from node 2 to node 1.
// CHECK-LABEL: func.func @shifted_rows(
// CHECK: call @dhir_comm_allgather(
// CHECK: memref.copy {{.*}} : memref<8x4xf32> to memref<8x4xf32, strided
// CHECK: call @dhir_comm_gather(
// CHECK: return
func.func @shifted_rows(%x: memref<8x4xf32> {dhir.replicated}, %out: memref<10x4xf32>) {
  %a = memref.alloc() : memref<8x4xf32>
  %b = memref.alloc() : memref<10x4xf32>
  %zero = arith.constant 0.0 : f32
  linalg.add ins(%x, %x : memref<8x4xf32>, memref<8x4xf32>) outs(%a : memref<8x4xf32>)
  linalg.fill ins(%zero : f32) outs(%b : memref<10x4xf32>)
  %inner = memref.subview %b[1, 0] [8, 4] [1, 1] : memref<10x4xf32> to memref<8x4xf32, strided<[4, 1], offset: 4>>
  memref.copy %a, %inner : memref<8x4xf32> to memref<8x4xf32, strided<[4, 1], offset: 4>>
  linalg.mul ins(%b, %b : memref<10x4xf32>, memref<10x4xf32>) outs(%out : memref<10x4xf32>)
  memref.dealloc %b : memref<10x4xf32>
  memref.dealloc %a : memref<8x4xf32>
  return
}

// A view created before the copy is read afterwards on all nodes.
// CHECK-LABEL: func.func @target_observer(
// CHECK: call @dhir_comm_allgather(
// CHECK: memref.copy {{.*}} : memref<8x4xf32> to memref<8x4xf32>
// CHECK: call @dhir_comm_gather(
// CHECK: memref.load {{.*}} : memref<1x4xf32, strided
// CHECK: return
func.func @target_observer(%x: memref<8x4xf32> {dhir.replicated}, %out: memref<8x4xf32>) {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<8x4xf32>
  %b = memref.alloc() : memref<8x4xf32>
  %last = memref.subview %b[7, 0] [1, 4] [1, 1] : memref<8x4xf32> to memref<1x4xf32, strided<[4, 1], offset: 28>>
  linalg.add ins(%x, %x : memref<8x4xf32>, memref<8x4xf32>) outs(%a : memref<8x4xf32>)
  memref.copy %a, %b : memref<8x4xf32> to memref<8x4xf32>
  linalg.mul ins(%b, %b : memref<8x4xf32>, memref<8x4xf32>) outs(%out : memref<8x4xf32>)
  %value = memref.load %last[%c0, %c0] : memref<1x4xf32, strided<[4, 1], offset: 28>>
  memref.store %value, %out[%c0, %c0] : memref<8x4xf32>
  memref.dealloc %b : memref<8x4xf32>
  memref.dealloc %a : memref<8x4xf32>
  return
}

// A separate serial reader of the source still needs all rows.
// CHECK-LABEL: func.func @source_observer(
// CHECK: call @dhir_comm_allgather(
// CHECK: memref.copy
// CHECK: call @dhir_comm_gather(
// CHECK: memref.copy {{.*}}, %arg2 : memref<8x4xf32> to memref<8x4xf32>
// CHECK: return
func.func @source_observer(%x: memref<8x4xf32> {dhir.replicated}, %out: memref<8x4xf32>, %snapshot: memref<8x4xf32>) {
  %a = memref.alloc() : memref<8x4xf32>
  %b = memref.alloc() : memref<8x4xf32>
  linalg.add ins(%x, %x : memref<8x4xf32>, memref<8x4xf32>) outs(%a : memref<8x4xf32>)
  memref.copy %a, %b : memref<8x4xf32> to memref<8x4xf32>
  linalg.mul ins(%b, %b : memref<8x4xf32>, memref<8x4xf32>) outs(%out : memref<8x4xf32>)
  memref.copy %a, %snapshot : memref<8x4xf32> to memref<8x4xf32>
  memref.dealloc %b : memref<8x4xf32>
  memref.dealloc %a : memref<8x4xf32>
  return
}

// Insert zeros between columns, then regroup each padded row. Neither
// the gaps nor the reshape change which rank reads each row.
// CHECK-LABEL: func.func @strided_reshape(
// CHECK-COUNT-4: memref.copy {{.*}} : memref<2x4xf32{{.*}} to memref<2x4xf32, strided<[8, 2]
// CHECK-NOT: memref.copy
// CHECK: memref.expand_shape
// CHECK: call @dhir_comm_gather(
// CHECK: return
func.func @strided_reshape(%x: memref<8x4xf32> {dhir.replicated}, %out: memref<8x2x4xf32>) {
  %a = memref.alloc() : memref<8x4xf32>
  %b = memref.alloc() : memref<8x8xf32>
  %zero = arith.constant 0.0 : f32
  linalg.add ins(%x, %x : memref<8x4xf32>, memref<8x4xf32>) outs(%a : memref<8x4xf32>)
  linalg.fill ins(%zero : f32) outs(%b : memref<8x8xf32>)
  %even = memref.subview %b[0, 0] [8, 4] [1, 2] : memref<8x8xf32> to memref<8x4xf32, strided<[8, 2]>>
  memref.copy %a, %even : memref<8x4xf32> to memref<8x4xf32, strided<[8, 2]>>
  %rows = memref.expand_shape %b [[0], [1, 2]] output_shape [8, 2, 4] : memref<8x8xf32> into memref<8x2x4xf32>
  linalg.mul ins(%rows, %rows : memref<8x2x4xf32>, memref<8x2x4xf32>) outs(%out : memref<8x2x4xf32>)
  memref.dealloc %b : memref<8x8xf32>
  memref.dealloc %a : memref<8x4xf32>
  return
}

// Two independent producers supply adjacent columns. Forward the assembled
// rows after the original source buffers have been released.
// CHECK-LABEL: func.func @forward_assembly(
// CHECK-COUNT-8: memref.copy {{.*}} : memref<2x2xf32{{.*}} to memref<2x2xf32, strided<[4, 1]
// CHECK-COUNT-2: memref.dealloc {{.*}} : memref<8x2xf32>
// CHECK-COUNT-4: memref.copy {{.*}} : memref<2x4xf32{{.*}} to memref<2x4xf32
// CHECK-NOT: memref.copy
// CHECK: call @dhir_comm_gather(
// CHECK: return
func.func @forward_assembly(%x: memref<8x2xf32> {dhir.replicated}, %out: memref<8x4xf32>) {
  %a = memref.alloc() : memref<8x2xf32>
  %b = memref.alloc() : memref<8x2xf32>
  %t = memref.alloc() : memref<8x4xf32>
  %p = memref.alloc() : memref<8x4xf32>
  linalg.add ins(%x, %x : memref<8x2xf32>, memref<8x2xf32>) outs(%a : memref<8x2xf32>)
  linalg.mul ins(%x, %x : memref<8x2xf32>, memref<8x2xf32>) outs(%b : memref<8x2xf32>)
  %l = memref.subview %t[0, 0] [8, 2] [1, 1] : memref<8x4xf32> to memref<8x2xf32, strided<[4, 1]>>
  memref.copy %a, %l : memref<8x2xf32> to memref<8x2xf32, strided<[4, 1]>>
  %r = memref.subview %t[0, 2] [8, 2] [1, 1] : memref<8x4xf32> to memref<8x2xf32, strided<[4, 1], offset: 2>>
  memref.copy %b, %r : memref<8x2xf32> to memref<8x2xf32, strided<[4, 1], offset: 2>>
  memref.dealloc %a : memref<8x2xf32>
  memref.dealloc %b : memref<8x2xf32>
  memref.copy %t, %p : memref<8x4xf32> to memref<8x4xf32>
  linalg.mul ins(%p, %p : memref<8x4xf32>, memref<8x4xf32>) outs(%out : memref<8x4xf32>)
  memref.dealloc %p : memref<8x4xf32>
  memref.dealloc %t : memref<8x4xf32>
  return
}

// A constant SSA offset proves the extent but cannot establish static
// disjointness between the two interleaved column spans during replay.
// CHECK-LABEL: func.func @ssa_offset(
// CHECK: call @dhir_comm_allgather(
// CHECK-COUNT-2: memref.copy {{.*}} : memref<8x2xf32> to memref<8x2xf32, strided
// CHECK: call @dhir_comm_gather(
// CHECK: return
func.func @ssa_offset(%x: memref<8x2xf32> {dhir.replicated}, %out: memref<8x4xf32>) {
  %two = arith.constant 2 : index
  %a = memref.alloc() : memref<8x2xf32>
  %t = memref.alloc() : memref<8x4xf32>
  linalg.add ins(%x, %x : memref<8x2xf32>, memref<8x2xf32>) outs(%a : memref<8x2xf32>)
  %l = memref.subview %t[0, 0] [8, 2] [1, 1] : memref<8x4xf32> to memref<8x2xf32, strided<[4, 1]>>
  memref.copy %a, %l : memref<8x2xf32> to memref<8x2xf32, strided<[4, 1]>>
  %r = memref.subview %t[0, %two] [8, 2] [1, 1] : memref<8x4xf32> to memref<8x2xf32, strided<[4, 1], offset: ?>>
  memref.copy %a, %r : memref<8x2xf32> to memref<8x2xf32, strided<[4, 1], offset: ?>>
  linalg.mul ins(%t, %t : memref<8x4xf32>, memref<8x4xf32>) outs(%out : memref<8x4xf32>)
  memref.dealloc %t : memref<8x4xf32>
  memref.dealloc %a : memref<8x2xf32>
  return
}

// The copy accepts an unranked target. No slicing proof is available.
// CHECK-LABEL: func.func @unranked(
// CHECK: call @dhir_comm_allgather(
// CHECK: memref.copy {{.*}} : memref<8x4xf32> to memref<*xf32>
// CHECK: return
func.func @unranked(%x: memref<8x4xf32> {dhir.replicated}, %out: memref<*xf32>) {
  %a = memref.alloc() : memref<8x4xf32>
  linalg.add ins(%x, %x : memref<8x4xf32>, memref<8x4xf32>) outs(%a : memref<8x4xf32>)
  memref.copy %a, %out : memref<8x4xf32> to memref<*xf32>
  memref.dealloc %a : memref<8x4xf32>
  return
}
