// REQUIRES: tier1, mpi
// DHIR-CATEGORY: memory
// RUN: env DHIR_DISTRIBUTE_MIN_WORK=0 %run_mpi %s --driver %S/private_pad_chain_driver.c --np 2 --config %configs/system_config_2_cpu.json
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --emit-bytecode | %dhir_opt --convert-dhir-to-mpi | FileCheck %s --check-prefix=MPI
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --linalg-to-dhir --distribute-min-work=0 | FileCheck %s

// Both the convolution and the pool split over the odd batch. The pool's
// uninitialized window supplies dimensions only. The second copy reads only
// each owner's result and preserves the surrounding fill on that node.
// CHECK-LABEL: func.func @private_pad_chain(
// CHECK: memref.copy %arg0,
// CHECK-COUNT-2: partitioned = true
// CHECK: memref.copy
// CHECK-COUNT-2: partitioned = true
// CHECK: memref.copy
// MPI-LABEL: func.func @private_pad_chain(
// MPI: memref.copy %arg0, %[[PACK:.*]] :
// MPI: call @dhir_comm_bcast(
// MPI: memref.copy %[[PACK]], {{.*}} to memref<5x1x4x4xf32, strided
// MPI: memref.dealloc %[[PACK]]
// MPI-NOT: call @dhir_comm_
// MPI: memref.copy {{.*}} : memref<3x1x4x4xf32, strided{{.*}} to memref<3x1x4x4xf32, strided{{.*}}offset: 7>
// MPI-NOT: call @dhir_comm_
// MPI: memref.copy {{.*}} : memref<2x1x4x4xf32, strided{{.*}} to memref<2x1x4x4xf32, strided{{.*}}offset: 115>
// MPI: call @dhir_comm_allgather(
// MPI: memref.copy {{.*}}, %arg1

memref.global "private" constant @weights : memref<1x1x3x3xf32> = dense<1.0>

func.func @private_pad_chain(%in: memref<5x1x4x4xf32, strided<[?, ?, ?, ?], offset: ?>>, %out: memref<5x1x4x4xf32>) {
  %zero = arith.constant 0.0 : f32
  %a = arith.constant -3.0 : f32
  %b = arith.constant 7.0 : f32
  %w = memref.get_global @weights : memref<1x1x3x3xf32>
  %p = memref.alloc() : memref<5x1x6x6xf32>
  linalg.fill ins(%a : f32) outs(%p : memref<5x1x6x6xf32>)
  %inner = memref.subview %p[0, 0, 1, 1] [5, 1, 4, 4] [1, 1, 1, 1]
    : memref<5x1x6x6xf32> to memref<5x1x4x4xf32, strided<[36, 36, 6, 1], offset: 7>>
  memref.copy %in, %inner : memref<5x1x4x4xf32, strided<[?, ?, ?, ?], offset: ?>> to memref<5x1x4x4xf32, strided<[36, 36, 6, 1], offset: 7>>
  %t = memref.alloc() : memref<5x1x4x4xf32>
  linalg.fill ins(%zero : f32) outs(%t : memref<5x1x4x4xf32>)
  linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
    ins(%p, %w : memref<5x1x6x6xf32>, memref<1x1x3x3xf32>) outs(%t : memref<5x1x4x4xf32>)
  %q = memref.alloc() : memref<5x1x6x6xf32>
  linalg.fill ins(%b : f32) outs(%q : memref<5x1x6x6xf32>)
  %other = memref.subview %q[0, 0, 1, 1] [5, 1, 4, 4] [1, 1, 1, 1]
    : memref<5x1x6x6xf32> to memref<5x1x4x4xf32, strided<[36, 36, 6, 1], offset: 7>>
  memref.copy %t, %other : memref<5x1x4x4xf32> to memref<5x1x4x4xf32, strided<[36, 36, 6, 1], offset: 7>>
  %y = memref.alloc() : memref<5x1x4x4xf32>
  linalg.fill ins(%zero : f32) outs(%y : memref<5x1x4x4xf32>)
  %window = memref.alloc() : memref<3x3xf32>
  linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
    ins(%q, %window : memref<5x1x6x6xf32>, memref<3x3xf32>) outs(%y : memref<5x1x4x4xf32>)
  memref.copy %y, %out : memref<5x1x4x4xf32> to memref<5x1x4x4xf32>
  memref.dealloc %window : memref<3x3xf32>
  memref.dealloc %y : memref<5x1x4x4xf32>
  memref.dealloc %q : memref<5x1x6x6xf32>
  memref.dealloc %t : memref<5x1x4x4xf32>
  memref.dealloc %p : memref<5x1x6x6xf32>
  return
}
