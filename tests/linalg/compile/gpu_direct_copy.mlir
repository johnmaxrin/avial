// REQUIRES: tier0
// DHIR-CATEGORY: gpu-kernels
// A GPU task's buffer that is contiguous, such as a whole buffer or some of its
// rows, is copied straight to and from the device; only one with gaps goes
// through a host copy. An output of which the task writes every element without
// reading any is not copied to the device. Before, every buffer went through a
// host copy, both ways, and every output was copied in.
// RUN: %dhir_opt %s %config_2_gpu --linalg-to-dhir --distribute-min-work=0 | FileCheck %s --check-prefix=TASKS
// RUN: %dhir_opt %s %config_2_gpu --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s
// RUN: %dhir_opt %s %config_2_gpu --mpi-impl=mpich --gpu-binary-format=isa --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi --lower-to-llvm | FileCheck %s --check-prefix=LLVM

// TASKS-LABEL: func.func @rows(
// TASKS-COUNT-2: overwrittenOutputs = array<i64: 0>
// TASKS-LABEL: func.func @accumulate(
// TASKS-NOT:     overwrittenOutputs
// TASKS-LABEL: func.func @columns(

// Node 1's 8 rows start at element 128, byte 512.
// CHECK-LABEL: func.func @rows(
// CHECK-SAME:    %[[A:.*]]: memref<16x16xf32> {dhir.replicated}, %[[O:.*]]: memref<16x16xf32>)
// CHECK-DAG:     %[[IN:.*]] = memref.subview %[[A]][8, 0] [8, 16] [1, 1]
// CHECK-DAG:     %[[OUT:.*]] = memref.subview %[[O]][8, 0] [8, 16] [1, 1]
// CHECK:         scf.if
// CHECK:         scf.if
// CHECK-NOT:       memref.alloc(
// CHECK-NOT:       memref.copy
// CHECK:           memref.extract_aligned_pointer_as_index %[[OUT]]
// CHECK:           arith.constant 512 : index
// CHECK:           %[[HOUT:.*]] = builtin.unrealized_conversion_cast {{.*}} to memref<8x16xf32>
// CHECK-NEXT:      %[[DOUT:.*]] = gpu.alloc () : memref<8x16xf32>
// CHECK-NOT:       gpu.memcpy
// CHECK:           memref.extract_aligned_pointer_as_index %[[IN]]
// CHECK:           %[[HIN:.*]] = builtin.unrealized_conversion_cast {{.*}} to memref<8x16xf32>
// CHECK-NEXT:      %[[DIN:.*]] = gpu.alloc () : memref<8x16xf32>
// CHECK-NEXT:      gpu.memcpy %[[DIN]], %[[HIN]]
// CHECK-NOT:       gpu.memcpy
// CHECK:           gpu.launch_func
// CHECK-NEXT:      gpu.memcpy %[[HOUT]], %[[DOUT]]
// CHECK-NEXT:      gpu.dealloc %[[DOUT]]
// CHECK-NEXT:      gpu.dealloc %[[DIN]]
// CHECK-NEXT:    }
// LLVM-LABEL: llvm.func @rows(
// LLVM-COUNT-4: llvm.call @mgpuMemcpy(
// LLVM-NOT:   llvm.call @mgpuMemcpy(
// LLVM-LABEL: llvm.func @accumulate(
func.func @rows(%a: memref<16x16xf32> {dhir.replicated}, %o: memref<16x16xf32>) {
  linalg.generic {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>], iterator_types = ["parallel", "parallel"]}
      ins(%a : memref<16x16xf32>) outs(%o : memref<16x16xf32>) {
  ^bb0(%x: f32, %out: f32):
    %n = arith.negf %x : f32
    linalg.yield %n : f32
  }
  return
}

// The matmul adds to its output, so that is copied in. %b is a whole buffer:
// it is copied as it is.
// CHECK-LABEL: func.func @accumulate(
// CHECK-SAME:    %{{.*}}: memref<4x4xf32> {dhir.replicated}, %[[B:.*]]: memref<4x4xf32> {dhir.replicated}, %{{.*}}: memref<4x4xf32> {dhir.replicated})
// CHECK:         scf.if
// CHECK-NOT:       memref.alloc(
// CHECK-NOT:       memref.copy
// CHECK:           %[[HOUT:.*]] = builtin.unrealized_conversion_cast {{.*}} to memref<2x4xf32>
// CHECK-NEXT:      %[[DOUT:.*]] = gpu.alloc () : memref<2x4xf32>
// CHECK-NEXT:      gpu.memcpy %[[DOUT]], %[[HOUT]]
// CHECK:           %[[DB:.*]] = gpu.alloc () : memref<4x4xf32>
// CHECK-NEXT:      gpu.memcpy %[[DB]], %[[B]]
// CHECK:           gpu.launch_func
// CHECK-NEXT:      gpu.memcpy %[[HOUT]], %[[DOUT]]
func.func @accumulate(%a: memref<4x4xf32> {dhir.replicated}, %b: memref<4x4xf32> {dhir.replicated}, %o: memref<4x4xf32> {dhir.replicated}) {
  linalg.matmul ins(%a, %b : memref<4x4xf32>, memref<4x4xf32>) outs(%o : memref<4x4xf32>)
  return
}

// The first 3 of 8 columns have gaps between their rows.
// CHECK-LABEL: func.func @columns(
// CHECK:         scf.if
// CHECK:           gpu.alloc () : memref<2x3xf32>
// CHECK:           %[[TMP:.*]] = memref.alloc() : memref<2x3xf32>
// CHECK-NEXT:      memref.copy %{{.*}}, %[[TMP]]
// CHECK-NEXT:      %[[DEV:.*]] = gpu.alloc () : memref<2x3xf32>
// CHECK-NEXT:      gpu.memcpy %[[DEV]], %[[TMP]]
// CHECK:           gpu.launch_func
// CHECK:           memref.dealloc %[[TMP]]
func.func @columns(%a: memref<4x8xf32>, %o: memref<4x3xf32>) {
  %cols = memref.subview %a[0, 0] [4, 3] [1, 1] : memref<4x8xf32> to memref<4x3xf32, strided<[8, 1]>>
  linalg.add ins(%cols, %cols : memref<4x3xf32, strided<[8, 1]>>, memref<4x3xf32, strided<[8, 1]>>) outs(%o : memref<4x3xf32>)
  return
}
