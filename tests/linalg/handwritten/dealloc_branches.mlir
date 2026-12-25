// REQUIRES: tier1, mpi
// DHIR-CATEGORY: memory (dhir-bufferize frees buffers that a select or an scf.if picks: after their last use through the alias, and only when owned).
// RUN: %run_mpi %s --driver %S/dealloc_branches_driver.c --np 4

#id = affine_map<(i, j) -> (i, j)>

// out = (c ? a + b : a * b) + ((a + a) + a). Both operands of the select are
// freed after the last task that reads the select's result, which the chain
// on the right delays.
func.func @select_sum(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>, %c: i1) -> tensor<16x16xf32> {
  %e = tensor.empty() : tensor<16x16xf32>
  %s = linalg.add ins(%a, %b : tensor<16x16xf32>, tensor<16x16xf32>) outs(%e : tensor<16x16xf32>) -> tensor<16x16xf32>
  %e2 = tensor.empty() : tensor<16x16xf32>
  %m = linalg.mul ins(%a, %b : tensor<16x16xf32>, tensor<16x16xf32>) outs(%e2 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %r = arith.select %c, %s, %m : tensor<16x16xf32>
  %e3 = tensor.empty() : tensor<16x16xf32>
  %t = linalg.add ins(%a, %a : tensor<16x16xf32>, tensor<16x16xf32>) outs(%e3 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %e4 = tensor.empty() : tensor<16x16xf32>
  %t2 = linalg.add ins(%t, %a : tensor<16x16xf32>, tensor<16x16xf32>) outs(%e4 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %e5 = tensor.empty() : tensor<16x16xf32>
  %o = linalg.add ins(%r, %t2 : tensor<16x16xf32>, tensor<16x16xf32>) outs(%e5 : tensor<16x16xf32>) -> tensor<16x16xf32>
  return %o : tensor<16x16xf32>
}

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
