// REQUIRES: tier1, mpi
// DHIR-CATEGORY: multi-output (row max + argmax: two outputs per task)
// Always check the two caller-visible outputs on root. When split, the
// second consumer reads every row of both outputs on every rank.
// RUN: %run_mpi %s --driver %S/argmax_rows_driver.c --np 4
// RUN: env DHIR_DISTRIBUTE_MIN_WORK=0 %run_mpi %s --driver %S/argmax_rows_driver.c --np 4 -- --check-peers

#in = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>
#col = affine_map<(d0, d1) -> (d1)>

func.func @argmax_rows(%x: memref<6x8xf32>, %vals: memref<6xf32>, %idx: memref<6xi64>) {
  %ninf = arith.constant 0xFF800000 : f32
  %zero = arith.constant 0 : i64
  linalg.fill ins(%ninf : f32) outs(%vals : memref<6xf32>)
  linalg.fill ins(%zero : i64) outs(%idx : memref<6xi64>)
  linalg.generic {indexing_maps = [#in, #row, #row], iterator_types = ["parallel", "reduction"]}
      ins(%x : memref<6x8xf32>) outs(%vals, %idx : memref<6xf32>, memref<6xi64>) {
  ^bb0(%in: f32, %v: f32, %i: i64):
    %j = linalg.index 1 : index
    %ji = arith.index_cast %j : index to i64
    %gt = arith.cmpf ogt, %in, %v : f32
    %nv = arith.select %gt, %in, %v : f32
    %ni = arith.select %gt, %ji, %i : i64
    linalg.yield %nv, %ni : f32, i64
  }
  return
}

// out[i][j] = vals[j] + idx[j] + i: each rank's rows of out read all of vals
// and idx.
func.func @argmax_rows_bcast(%x: memref<6x8xf32>, %vals: memref<6xf32>, %idx: memref<6xi64>,
                             %out: memref<4x6xf32>) {
  %ninf = arith.constant 0xFF800000 : f32
  %zero = arith.constant 0 : i64
  linalg.fill ins(%ninf : f32) outs(%vals : memref<6xf32>)
  linalg.fill ins(%zero : i64) outs(%idx : memref<6xi64>)
  linalg.generic {indexing_maps = [#in, #row, #row], iterator_types = ["parallel", "reduction"]}
      ins(%x : memref<6x8xf32>) outs(%vals, %idx : memref<6xf32>, memref<6xi64>) {
  ^bb0(%in: f32, %v: f32, %i: i64):
    %j = linalg.index 1 : index
    %ji = arith.index_cast %j : index to i64
    %gt = arith.cmpf ogt, %in, %v : f32
    %nv = arith.select %gt, %in, %v : f32
    %ni = arith.select %gt, %ji, %i : i64
    linalg.yield %nv, %ni : f32, i64
  }
  linalg.generic {indexing_maps = [#col, #col, #in], iterator_types = ["parallel", "parallel"]}
      ins(%vals, %idx : memref<6xf32>, memref<6xi64>) outs(%out : memref<4x6xf32>) {
  ^bb0(%v: f32, %i: i64, %o: f32):
    %r = linalg.index 0 : index
    %ri = arith.index_cast %r : index to i64
    %if = arith.sitofp %i : i64 to f32
    %rf = arith.sitofp %ri : i64 to f32
    %s = arith.addf %v, %if : f32
    %t = arith.addf %s, %rf : f32
    linalg.yield %t : f32
  }
  return
}
