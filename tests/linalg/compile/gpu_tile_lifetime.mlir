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
// Link arguments name the prior acquisition (-1 for fresh storage), whether
// the next launch retains this slot, and whether host write-back is discharged.
// CHECK-LABEL: func.func @elementwise(
// CHECK: call @dhir_gpu_task_uses({{.*}}, %c6_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_task_link(%c-1_i32{{[_0-9]*}}, %c1_i32{{[_0-9]*}}, %c1_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_task_uses({{.*}}, %c1_i32{{[_0-9]*}})
// CHECK-NOT: call @dhir_gpu_task_link(
// CHECK: call @dhir_gpu_task_uses({{.*}}, %c1_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_task_link(%c-1_i32{{[_0-9]*}}, %c1_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_acquire(%c0_i32
// CHECK: call @dhir_gpu_acquire(%c1_i32
// CHECK: call @dhir_gpu_acquire(%c2_i32
// CHECK-NOT: call @dhir_gpu_acquire(
// CHECK: gpu.launch_func
// CHECK-NEXT: call @dhir_gpu_task_done()
// CHECK-NOT: @dhir_gpu_{{host_access|sync_host|before_exchange}}
// CHECK: call @dhir_gpu_task_uses({{.*}}, %c6_i32{{[_0-9]*}})
// CHECK-NOT: call @dhir_gpu_task_link(
// CHECK: call @dhir_gpu_task_uses({{.*}}, %c1_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_task_link(%c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_task_uses({{.*}}, %c1_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_task_link(%c2_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}})
// CHECK: call @dhir_gpu_acquire(%c0_i32
// CHECK: call @dhir_gpu_acquire(%c1_i32
// CHECK: call @dhir_gpu_acquire(%c2_i32
// CHECK-NOT: call @dhir_gpu_acquire(
// CHECK: gpu.launch_func
// CHECK-NEXT: call @dhir_gpu_task_done()
// CHECK: call @dhir_gpu_discard(
// CHECK-NEXT: memref.dealloc
// CHECK-NEXT: call @dhir_gpu_sync_host()
// CHECK-NEXT: mpi.barrier

// An observable copy splits the verified chain. The runtime can still make
// the copy on the device and must supply current bytes to the caller.
// RUN: %dhir_opt %s %config_1_gpu --linalg-to-dhir --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=HOST
// HOST-LABEL: func.func @observer(
// HOST: %[[TEMP:.*]] = memref.alloc()
// HOST-NOT: call @dhir_gpu_task_link(
// HOST: gpu.launch_func
// HOST-NEXT: call @dhir_gpu_task_done()
// HOST: memref.extract_aligned_pointer_as_index %arg3
// HOST: %[[ADDR:.*]] = memref.extract_aligned_pointer_as_index %[[TEMP]]
// HOST-NEXT: %[[INT:.*]] = arith.index_cast %[[ADDR]]
// HOST-NEXT: %[[SRC:.*]] = llvm.inttoptr %[[INT]]
// HOST: call @dhir_gpu_copy({{.*}}, %[[SRC]], %{{.*}})
// HOST-NOT: call @dhir_gpu_task_link(
// HOST: gpu.launch_func
// HOST-NEXT: call @dhir_gpu_task_done()
// HOST: call @dhir_gpu_discard(
// HOST-NEXT: memref.dealloc
// HOST: call @dhir_gpu_sync_host()
// HOST-NEXT: mpi.barrier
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
// PUBLIC: call @dhir_gpu_task_uses({{.*}}, %c3_i32{{[_0-9]*}})
// PUBLIC: call @dhir_gpu_task_link(%c-1_i32{{[_0-9]*}}, %c1_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}})
// PUBLIC: gpu.launch_func
// PUBLIC-NEXT: call @dhir_gpu_task_done()
// PUBLIC-NOT: @dhir_gpu_{{host_access|sync_host|before_exchange}}
// PUBLIC: call @dhir_gpu_task_uses({{.*}}, %c6_i32{{[_0-9]*}})
// PUBLIC: call @dhir_gpu_task_uses({{.*}}, %c1_i32{{[_0-9]*}})
// PUBLIC: call @dhir_gpu_task_link(%c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}})
// PUBLIC: gpu.launch_func
// PUBLIC-NEXT: call @dhir_gpu_task_done()
// PUBLIC: call @dhir_gpu_sync_host()
// PUBLIC-NEXT: mpi.barrier

// RUN: %dhir_opt %s %config_1_gpu --linalg-to-dhir --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=PRIVATE
// PRIVATE-LABEL: func.func @private_matmul(
// PRIVATE: call @dhir_gpu_fill(
// PRIVATE: call @dhir_gpu_task_uses({{.*}}, %c3_i32{{[_0-9]*}})
// PRIVATE: call @dhir_gpu_task_link(%c-1_i32{{[_0-9]*}}, %c1_i32{{[_0-9]*}}, %c1_i32{{[_0-9]*}})
// PRIVATE: gpu.launch_func
// PRIVATE-NEXT: call @dhir_gpu_task_done()
// PRIVATE-NOT: @dhir_gpu_{{host_access|sync_host|before_exchange}}
// PRIVATE: call @dhir_gpu_task_uses({{.*}}, %c6_i32{{[_0-9]*}})
// PRIVATE: call @dhir_gpu_task_uses({{.*}}, %c1_i32{{[_0-9]*}})
// PRIVATE: call @dhir_gpu_task_link(%c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}})
// PRIVATE: gpu.launch_func
// PRIVATE-NEXT: call @dhir_gpu_task_done()
// PRIVATE: call @dhir_gpu_discard(
// PRIVATE-NEXT: memref.dealloc
// PRIVATE: call @dhir_gpu_sync_host()
// PRIVATE-NEXT: mpi.barrier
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
// view is current on the device. Only %b (slot 2) can be carried whole.
// The runtime receives the shifted address for the overlapping read.
// PRIVATE-LABEL: func.func @shifted(
// PRIVATE: call @dhir_gpu_task_uses({{.*}}, %c6_i32{{[_0-9]*}})
// PRIVATE-NOT: call @dhir_gpu_task_link(
// PRIVATE: call @dhir_gpu_task_uses({{.*}}, %c1_i32{{[_0-9]*}})
// PRIVATE-NOT: call @dhir_gpu_task_link(
// PRIVATE: call @dhir_gpu_task_uses({{.*}}, %c1_i32{{[_0-9]*}})
// PRIVATE: call @dhir_gpu_task_link(%c-1_i32{{[_0-9]*}}, %c1_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}})
// PRIVATE: gpu.launch_func
// PRIVATE-NEXT: call @dhir_gpu_task_done()
// PRIVATE: %[[SHIFT:.*]] = memref.subview %{{.*}}[1] [5] [1]
// PRIVATE: call @dhir_gpu_task_uses({{.*}}, %c6_i32{{[_0-9]*}})
// PRIVATE: %[[BASE:.*]] = memref.extract_aligned_pointer_as_index %[[SHIFT]]
// PRIVATE-NEXT: %[[FOUR:.*]] = arith.constant 4 : index
// PRIVATE-NEXT: %[[START:.*]] = arith.addi %[[BASE]], %[[FOUR]]
// PRIVATE-NEXT: %[[INT:.*]] = arith.index_cast %[[START]]
// PRIVATE-NEXT: %[[PTR:.*]] = llvm.inttoptr %[[INT]]
// PRIVATE: call @dhir_gpu_task_uses({{.*}}, %[[PTR]], %{{.*}}, %c1_i32{{[_0-9]*}})
// PRIVATE-NOT: call @dhir_gpu_task_link(
// PRIVATE: call @dhir_gpu_task_uses({{.*}}, %c1_i32{{[_0-9]*}})
// PRIVATE: call @dhir_gpu_task_link(%c2_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}})
// PRIVATE: gpu.launch_func
// PRIVATE-NEXT: call @dhir_gpu_task_done()
// PRIVATE: call @dhir_gpu_discard(
// PRIVATE-NEXT: memref.dealloc
// PRIVATE: call @dhir_gpu_sync_host()
// PRIVATE-NEXT: mpi.barrier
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
