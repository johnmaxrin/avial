// REQUIRES: tier0
// DHIR-CATEGORY: gpu-kernels
// A GPU task whose body reads a buffer it does not take as an operand (here a
// constant table, as torch-mlir's embedding lookup does) gets a device copy of
// it, like its inputs: the kernel cannot read host memory.

// RUN: %dhir_opt %s %config_1_gpu --linalg-to-dhir --allow-gpu-nodes --std-to-dhir --dhir-to-mpi | FileCheck %s
// CHECK-LABEL: func.func @lookup(
// CHECK:         %[[TABLE:.*]] = memref.get_global @table : memref<3x2xf32>
// CHECK:         scf.if
// CHECK:           memref.copy %[[TABLE]], %[[HOST:.*]] : memref<3x2xf32> to memref<3x2xf32>
// CHECK-NEXT:      %[[DEV:.*]] = gpu.alloc () : memref<3x2xf32>
// CHECK-NEXT:      gpu.memcpy %[[DEV]], %[[HOST]] : memref<3x2xf32>, memref<3x2xf32>
// CHECK:           gpu.launch_func {{.*}} args({{.*}}%[[DEV]] : memref<3x2xf32>
// CHECK:           gpu.dealloc %[[DEV]] : memref<3x2xf32>

memref.global "private" constant @table : memref<3x2xf32> = dense<[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]>
#in = affine_map<(d0, d1) -> (d0)>
#out = affine_map<(d0, d1) -> (d0, d1)>
func.func @lookup(%idx: memref<4xi64>, %o: memref<4x2xf32>) {
  %table = memref.get_global @table : memref<3x2xf32>
  linalg.generic {indexing_maps = [#in, #out], iterator_types = ["parallel", "parallel"]}
      ins(%idx : memref<4xi64>) outs(%o : memref<4x2xf32>) {
  ^bb0(%i: i64, %out: f32):
    %row = arith.index_cast %i : i64 to index
    %col = linalg.index 1 : index
    %v = memref.load %table[%row, %col] : memref<3x2xf32>
    linalg.yield %v : f32
  }
  return
}

// A buffer the body writes without taking it as an output is copied back
// after the kernel, like an output; otherwise the write would stay on the
// device.
// CHECK-LABEL: func.func @side_write(
// CHECK-SAME:    %[[SIDE:[^:]*]]: memref<5xf32>
// CHECK:         scf.if
// CHECK:           memref.copy %[[SIDE]], %[[SHOST:.*]] : memref<5xf32> to memref<5xf32>
// CHECK-NEXT:      %[[SDEV:.*]] = gpu.alloc () : memref<5xf32>
// CHECK:           gpu.launch_func {{.*}}%[[SDEV]] : memref<5xf32>
// CHECK:           gpu.memcpy %[[SHOST]], %[[SDEV]] : memref<5xf32>, memref<5xf32>
// CHECK-NEXT:      memref.copy %[[SHOST]], %[[SIDE]] : memref<5xf32> to memref<5xf32>
#id = affine_map<(d0) -> (d0)>
func.func @side_write(%in: memref<4xf32>, %o: memref<4xf32>, %side: memref<5xf32>) {
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%in : memref<4xf32>) outs(%o : memref<4xf32>) {
  ^bb0(%x: f32, %out: f32):
    %i = linalg.index 0 : index
    memref.store %x, %side[%i] : memref<5xf32>
    linalg.yield %x : f32
  }
  return
}
