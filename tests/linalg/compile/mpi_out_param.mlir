// REQUIRES: tier0
// DHIR-CATEGORY: mpi-lowering
// The stack slot MPI_Comm_rank, MPI_Comm_size and MPI_Comm_split write their
// result to is freed once the result is loaded (stackrestore), so that a query
// in a loop block (the MPI lowering runs after scf-to-cf) does not take more
// stack on each iteration (tests/linalg/handwritten/mpi_query_in_loop.mlir).
// RUN: %dhir_opt %s --convert-scf-to-cf --dhir-convert-mpi-to-llvm | FileCheck %s

// CHECK-LABEL: func.func @f(
// CHECK: ^bb2:
// CHECK: %[[S1:.*]] = llvm.intr.stacksave : !llvm.ptr
// CHECK-NEXT: %[[ONE1:.*]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT: %[[RANK:.*]] = llvm.alloca %[[ONE1]] x i32
// CHECK-NEXT: llvm.call @MPI_Comm_rank(%{{.*}}, %[[RANK]])
// CHECK-NEXT: llvm.load %[[RANK]] : !llvm.ptr -> i32
// CHECK-NEXT: llvm.intr.stackrestore %[[S1]] : !llvm.ptr
// CHECK: %[[S2:.*]] = llvm.intr.stacksave : !llvm.ptr
// CHECK-NEXT: %[[ONE2:.*]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT: %[[SIZE:.*]] = llvm.alloca %[[ONE2]] x i32
// CHECK-NEXT: llvm.call @MPI_Comm_size(%{{.*}}, %[[SIZE]])
// CHECK-NEXT: llvm.load %[[SIZE]] : !llvm.ptr -> i32
// CHECK-NEXT: llvm.intr.stackrestore %[[S2]] : !llvm.ptr
// CHECK: %[[S3:.*]] = llvm.intr.stacksave : !llvm.ptr
// CHECK-NEXT: %[[ONE3:.*]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT: %[[NEW:.*]] = llvm.alloca %[[ONE3]] x i32
// CHECK-NEXT: llvm.call @MPI_Comm_split(%{{.*}}, %{{.*}}, %{{.*}}, %[[NEW]])
// CHECK-NEXT: llvm.load %[[NEW]] : !llvm.ptr -> i32
// CHECK-NEXT: llvm.intr.stackrestore %[[S3]] : !llvm.ptr
// CHECK: cf.br ^bb1
module attributes {dlti.dl_spec = #dlti.dl_spec<"MPI:Implementation" = "MPICH">} {
  func.func @f(%n: index) -> i32 {
    %comm = mpi.comm_world : !mpi.comm
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %z = arith.constant 0 : i32
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (i32) {
      %rank = mpi.comm_rank(%comm) : i32
      %size = mpi.comm_size(%comm) : i32
      %new = mpi.comm_split(%comm, %rank, %rank) : !mpi.comm
      %t = arith.addi %acc, %rank : i32
      %s = arith.addi %t, %size : i32
      scf.yield %s : i32
    }
    return %r : i32
  }
}
