// REQUIRES: tier0
// DHIR-CATEGORY: mpi-lowering
// Dynamic strides can't be checked statically: dhir-to-mpi emits a check of the
// buffer's strides that runs before the buffer is sent, or, for a send from one
// node to another, leaves the check to the MPI lowering
// (tests/shared/compile/mpi_buffer_checks.mlir).
// RUN: %dhir_opt %s %config_4_cpu --std-to-dhir --linalg-to-dhir --distribute-min-work=0 --dhir-to-mpi --skip-mpi-init | FileCheck %s
// RUN: %dhir_opt %s %config_4_cpu --mpi-impl=mpich --std-to-dhir --linalg-to-dhir --distribute-min-work=0 --dhir-to-mpi --skip-mpi-init --lower-to-llvm | FileCheck %s --check-prefix=LLVM

// CHECK-LABEL: func.func @dyn_out
// CHECK-NOT: cf.assert
// CHECK: %[[ALL:.*]] = memref.subview %arg2[0, 0] [8, 6] [1, 1] : {{.*}} to memref<8x6xf32, strided<[?, ?], offset: ?>>
// CHECK: %{{.*}}, %{{.*}}, %{{.*}}:2, %[[STRIDES:.*]]:2 = memref.extract_strided_metadata %[[ALL]]
// CHECK-DAG: arith.cmpi eq, %[[STRIDES]]#0, %{{.*}} : index
// CHECK-DAG: arith.cmpi eq, %[[STRIDES]]#1, %{{.*}} : index
// CHECK: call @dhir_comm_check_contiguous(
// CHECK: call @dhir_comm_gather(
// CHECK-LABEL: func.func @one_node
// CHECK: mpi.recv(%{{.*}}) : memref<{{.*}}strided<[?], offset: ?>>
// LLVM-LABEL: llvm.func @one_node
// LLVM: llvm.call @__dhir_mpi_check_buffer(
// LLVM: llvm.call @MPI_Recv(
func.func @dyn_out(%a: memref<8x5xf32>, %b: memref<5x6xf32>,
                   %c: memref<8x6xf32, strided<[?, ?], offset: ?>>) {
  linalg.matmul ins(%a, %b : memref<8x5xf32>, memref<5x6xf32>)
                outs(%c : memref<8x6xf32, strided<[?, ?], offset: ?>>)
  return
}

#node3 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node3", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>
func.func @one_node(%o: memref<4xf32, strided<[?], offset: ?>>) {
  %c0 = arith.constant 0 : index
  %one = arith.constant 1.0 : f32
  %t = "dhir.task"(%o, %o) <{operandSegmentSizes = array<i32: 0, 1, 1, 0>, outRanges = array<i64: 0, 0>, target = #node3}> ({
    memref.store %one, %o[%c0] : memref<4xf32, strided<[?], offset: ?>>
    "dhir.yield"() : () -> ()
  }) {name = "0", partitioned = false} : (memref<4xf32, strided<[?], offset: ?>>, memref<4xf32, strided<[?], offset: ?>>) -> !dhir.taskref
  return
}
