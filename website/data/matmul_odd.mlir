func.func @matmul_odd(%A: memref<7x5xf32>,
                      %B: memref<5x6xf32>,
                      %C: memref<7x6xf32>) {
  linalg.matmul
    ins(%A, %B : memref<7x5xf32>, memref<5x6xf32>)
    outs(%C : memref<7x6xf32>)
  return
}
