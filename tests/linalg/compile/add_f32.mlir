// REQUIRES: tier0
// DHIR-CATEGORY: parallel
// Compile-only smoke test: tensor linalg -> bufferize -> dhir-opt -> LLVM IR (MPI calls checked, no mpirun).
// RUN: %lower_to_llvmir %s %t.ll
// RUN: FileCheck %s --input-file=%t.ll

// CHECK: define void @add_f32
// CHECK: call i32 @MPI_Comm_rank
// CHECK-DAG: call i32 @MPI_Recv
// CHECK-DAG: call i32 @MPI_Send
// CHECK: call i32 @MPI_Barrier

func.func @add_f32(%a: tensor<7x5xf32>, %b: tensor<7x5xf32>) -> tensor<7x5xf32> {
  %e = tensor.empty() : tensor<7x5xf32>
  %r = linalg.add ins(%a, %b : tensor<7x5xf32>, tensor<7x5xf32>) outs(%e : tensor<7x5xf32>) -> tensor<7x5xf32>
  return %r : tensor<7x5xf32>
}
