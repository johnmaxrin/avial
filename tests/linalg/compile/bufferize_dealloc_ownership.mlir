// REQUIRES: tier0
// DHIR-CATEGORY: memory
// Buffers whose owner is known only at run time: the free of a buffer an
// scf.if picks is conditional, and when ownership depends on several branches
// buffer-deallocation-pipeline emits a dealloc_helper function, which
// std-to-dhir keeps as a plain function that every rank calls. Both lower to
// LLVM. dealloc_branches.mlir runs the same functions.
// RUN: %dhir_opt %s --dhir-bufferize --dhir-attach-topology=config=%config_4_cpu --dhir-pipeline="linalg-to-dhir distribute-min-work=0 std-to-dhir dhir-to-mpi emit-mpi-init=false" | FileCheck %s
// RUN: %dhir_opt %s --dhir-bufferize --dhir-attach-topology="config=%config_4_cpu mpi-impl=openmpi" --dhir-pipeline="linalg-to-dhir distribute-min-work=0 std-to-dhir dhir-to-mpi emit-mpi-init=false lower-to-llvm" | FileCheck %s --check-prefix=LLVM

// CHECK-LABEL: func.func @pick(
// CHECK:         %[[BASE:[^,]*]], {{.*}} = memref.extract_strided_metadata
// CHECK:         scf.if %arg2 {
// CHECK-NEXT:      memref.dealloc %[[BASE]]
// CHECK-LABEL: func.func @helper(
// CHECK:         call @dealloc_helper(
// CHECK:       func.func private @dealloc_helper(
// CHECK-NOT:   dhir.schedule

// LLVM-DAG:    llvm.func @pick(
// LLVM-DAG:    llvm.func @helper(
// LLVM-DAG:    llvm.func @dealloc_helper(
// LLVM-DAG:    llvm.call @dealloc_helper(

// out = c ? matmul(a, b) : a with out[0][0] = matmul(a, b)[0][0]. The scf.if
// yields a new buffer or the argument, so the buffer is freed only if the
// function owns it, which is known only at run time.
func.func @pick(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>, %c: i1) -> tensor<16x16xf32> {
  %zero = arith.constant 0.0 : f32
  %one = arith.constant 1.0 : f32
  %c0 = arith.constant 0 : index
  %e = tensor.empty() : tensor<16x16xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e : tensor<16x16xf32>) -> tensor<16x16xf32>
  %mm = linalg.matmul ins(%a, %b : tensor<16x16xf32>, tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
  %r = scf.if %c -> tensor<16x16xf32> {
    %i = tensor.insert %one into %mm[%c0, %c0] : tensor<16x16xf32>
    scf.yield %i : tensor<16x16xf32>
  } else {
    scf.yield %a : tensor<16x16xf32>
  }
  %s = tensor.extract %mm[%c0, %c0] : tensor<16x16xf32>
  %r2 = tensor.insert %s into %r[%c0, %c0] : tensor<16x16xf32>
  return %r2 : tensor<16x16xf32>
}

// o = c ? a + a : a. Ownership of the buffer the second scf.if yields depends
// on both branches, so the frees go through the dealloc_helper function that
// buffer-deallocation-pipeline emits, which std-to-dhir keeps as a function.
func.func @helper(%c: i1, %a: memref<16xf32>, %o: memref<16xf32>) {
  %x = memref.alloc() : memref<16xf32>
  linalg.add ins(%a, %a : memref<16xf32>, memref<16xf32>) outs(%x : memref<16xf32>)
  %r = scf.if %c -> memref<16xf32> {
    scf.yield %x : memref<16xf32>
  } else {
    scf.yield %a : memref<16xf32>
  }
  %s = scf.if %c -> memref<16xf32> {
    %y = memref.alloc() : memref<16xf32>
    memref.copy %r, %y : memref<16xf32> to memref<16xf32>
    scf.yield %y : memref<16xf32>
  } else {
    scf.yield %r : memref<16xf32>
  }
  memref.copy %s, %o : memref<16xf32> to memref<16xf32>
  return
}
