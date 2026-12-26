// REQUIRES: tier0
// DHIR-CATEGORY: gpu-kernels
// Both task formation and mapped checkpoints keep the same exact tiles.
// RUN: %dhir_opt %S/../handwritten/gpu_reuse.mlir %config_1_gpu --linalg-to-dhir --std-to-dhir -o %t
// RUN: %dhir_opt %t --pass-pipeline='builtin.module(dhir-pipeline{dhir-to-mpi print-ownership})' 2>&1 | FileCheck %s --check-prefixes=TRACE,CHECK
// RUN: %dhir_opt %t --dhir-map-gpu-tasks --emit-bytecode | %dhir_opt --pass-pipeline='builtin.module(dhir-pipeline{dhir-to-mpi})' | FileCheck %s
// TRACE: binding=0 {{.*}} upload=0 download=0 retain-until-task=1 writeback=private-discharge bytes=80
// TRACE: binding=2 {{.*}} upload=1 download=0 retain-until-task=1
// TRACE: binding=1 {{.*}} upload=0 download=0 reuse-task=0 slot=0
// TRACE: binding=2 {{.*}} upload=0 download=0 reuse-task=0 slot=2
// CHECK-LABEL: func.func @elementwise(
// CHECK: %[[TEMP:.*]] = gpu.alloc
// CHECK: %[[A:.*]] = gpu.alloc
// CHECK: gpu.memcpy %[[A]],
// CHECK: %[[B:.*]] = gpu.alloc
// CHECK: gpu.memcpy %[[B]],
// CHECK: gpu.launch_func
// CHECK-NEXT: gpu.dealloc %[[A]] :
// CHECK-NOT: gpu.memcpy
// CHECK: %[[OUT:.*]] = gpu.alloc
// CHECK-NOT: gpu.memcpy
// CHECK: gpu.launch_func
// CHECK-NEXT: gpu.memcpy {{.*}}, %[[OUT]] :
// CHECK-NEXT: gpu.dealloc %[[OUT]] :
// CHECK-NEXT: gpu.dealloc %[[TEMP]] :
// CHECK-NEXT: gpu.dealloc %[[B]] :
// CHECK-NOT: gpu.alloc
// CHECK-NOT: gpu.memcpy
// CHECK: mpi.barrier

// A host read splits the device scope and must see a current temporary.
// RUN: %dhir_opt %s %config_1_gpu --linalg-to-dhir --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=HOST
// HOST-LABEL: func.func @observer(
// HOST: %[[D:.*]] = gpu.alloc
// HOST: gpu.launch_func
// HOST: gpu.memcpy {{.*}}, %[[D]] :
// HOST: gpu.dealloc %[[D]] :
// HOST: memref.copy
// HOST: gpu.memcpy
// HOST: gpu.launch_func
func.func @observer(%a: memref<5x4xf32>, %b: memref<5x4xf32>, %out: memref<5x4xf32>, %visible: memref<5x4xf32>) {
  %t = memref.alloc() : memref<5x4xf32>
  linalg.add ins(%a, %b : memref<5x4xf32>, memref<5x4xf32>) outs(%t : memref<5x4xf32>)
  memref.copy %t, %visible : memref<5x4xf32> to memref<5x4xf32>
  linalg.mul ins(%t, %b : memref<5x4xf32>, memref<5x4xf32>) outs(%out : memref<5x4xf32>)
  memref.dealloc %t : memref<5x4xf32>
  return
}

// An empty root-only exchange permits reuse, but %tmp is an output too.
// Its initial zero fill feeds the matmul and both results reach the host.
// RUN: %dhir_opt %S/../handwritten/matmul_relu.mlir %config_1_gpu --linalg-to-dhir --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=PUBLIC
// PUBLIC-LABEL: func.func @matmul_relu(
// PUBLIC: %[[TMP:.*]] = gpu.alloc
// PUBLIC-NEXT: gpu.memcpy %[[TMP]],
// PUBLIC: gpu.launch_func
// PUBLIC-NEXT: gpu.memcpy {{.*}}, %[[TMP]] :
// PUBLIC-NOT: gpu.dealloc %[[TMP]] :
// PUBLIC-NOT: gpu.memcpy
// PUBLIC: gpu.launch_func {{.*}}%[[TMP]] :
// PUBLIC-NEXT: gpu.memcpy
// PUBLIC: gpu.dealloc %[[TMP]] :
// PUBLIC: mpi.barrier

// RUN: %dhir_opt %s %config_1_gpu --linalg-to-dhir --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=PRIVATE
// PRIVATE-LABEL: func.func @private_matmul(
// PRIVATE: %[[D:.*]] = gpu.alloc
// PRIVATE-NEXT: gpu.memcpy %[[D]],
// PRIVATE: gpu.launch_func
// PRIVATE-NOT: gpu.memcpy
// PRIVATE: gpu.launch_func {{.*}}%[[D]] :
// PRIVATE-NEXT: gpu.memcpy
// PRIVATE: gpu.dealloc %[[D]] :
// PRIVATE: mpi.barrier
func.func @private_matmul(%a: memref<5x3xf32>, %b: memref<3x4xf32>, %out: memref<5x4xf32>) {
  %t = memref.alloc() : memref<5x4xf32>
  %z = arith.constant 0.0 : f32
  linalg.fill ins(%z : f32) outs(%t : memref<5x4xf32>)
  linalg.matmul ins(%a, %b : memref<5x3xf32>, memref<3x4xf32>) outs(%t : memref<5x4xf32>)
  linalg.generic {
      indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%t : memref<5x4xf32>) outs(%out : memref<5x4xf32>) {
    ^bb0(%x: f32, %y: f32):
      %positive = arith.cmpf ogt, %x, %z : f32
      %v = arith.select %positive, %x, %z : f32
      linalg.yield %v : f32
  }
  memref.dealloc %t : memref<5x4xf32>
  return
}

// Same logical shape and allocation but different offsets. Only the first
// view is current on the device. Its overlapping bytes must reach the host.
// PRIVATE-LABEL: func.func @shifted(
// PRIVATE: %[[FIRST:.*]] = gpu.alloc
// PRIVATE: gpu.launch_func
// PRIVATE-NEXT: gpu.memcpy {{.*}}, %[[FIRST]] :
// PRIVATE: gpu.dealloc %[[FIRST]] :
// PRIVATE: gpu.memcpy
// PRIVATE: gpu.launch_func
// PRIVATE: mpi.barrier
func.func @shifted(%a: memref<5xf32>, %b: memref<5xf32>, %out: memref<5xf32>) {
  %t = memref.alloc() : memref<6xf32>
  %z = arith.constant 0.0 : f32
  linalg.fill ins(%z : f32) outs(%t : memref<6xf32>)
  %first = memref.subview %t[0] [5] [1] : memref<6xf32> to memref<5xf32, strided<[1]>>
  linalg.add ins(%a, %b : memref<5xf32>, memref<5xf32>) outs(%first : memref<5xf32, strided<[1]>>)
  %other = memref.subview %t[1] [5] [1] : memref<6xf32> to memref<5xf32, strided<[1], offset: 1>>
  linalg.mul ins(%other, %b : memref<5xf32, strided<[1], offset: 1>>, memref<5xf32>) outs(%out : memref<5xf32>)
  memref.dealloc %t : memref<6xf32>
  return
}
