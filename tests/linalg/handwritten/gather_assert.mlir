// REQUIRES: tier1, mpi
// DHIR-CATEGORY: control-flow (cf.assert in a partitioned generic, as torch-mlir emits for an embedding lookup).
// The bounds checks lower to a branch to an abort, inside the loops the generic becomes.
// The abort is expected with --expect-fail, not `not`: the script keeps its work dir whenever it fails.
// On CPU nodes whatever DHIR_CONFIG_KIND is: under the mock GPU runtime a GPU task's kernel, and its assert, do not run.
// RUN: %run_mpi %s --driver %S/gather_assert_driver.c --np 4 --config %config_4_cpu
// RUN: rm -rf %t.out
// RUN: env DHIR_TEST_OUTPUT=%t.out %run_mpi %s --driver %S/gather_assert_driver.c --np 4 --config %config_4_cpu --expect-fail -- out-of-range 2>&1 | FileCheck %s
// RUN: ls -A %t.out/work | FileCheck %s --allow-empty --check-prefix=NOWORK
// NOWORK-NOT: {{.}}

// CHECK: index must be smaller than dim size

#ids = affine_map<(i, j) -> (i)>
#id = affine_map<(i, j) -> (i, j)>

memref.global "private" constant @table : memref<7x4xf32> = dense<[
  [0.0, 1.0, 2.0, 3.0], [10.0, 11.0, 12.0, 13.0], [20.0, 21.0, 22.0, 23.0],
  [30.0, 31.0, 32.0, 33.0], [40.0, 41.0, 42.0, 43.0], [50.0, 51.0, 52.0, 53.0],
  [60.0, 61.0, 62.0, 63.0]]>

func.func @gather_assert(%ids: memref<6xi64>, %out: memref<6x4xf32>) {
  %table = memref.get_global @table : memref<7x4xf32>
  %c7 = arith.constant 7 : index
  %c0_i64 = arith.constant 0 : i64
  linalg.generic {indexing_maps = [#ids, #id], iterator_types = ["parallel", "parallel"]}
      ins(%ids : memref<6xi64>) outs(%out : memref<6x4xf32>) {
  ^bb0(%in: i64, %o: f32):
    %row = arith.index_cast %in : i64 to index
    %col = linalg.index 1 : index
    %lt = arith.cmpi slt, %row, %c7 : index
    cf.assert %lt, "index must be smaller than dim size"
    %ge = arith.cmpi sge, %in, %c0_i64 : i64
    cf.assert %ge, "index must be larger or equal to 0"
    %v = memref.load %table[%row, %col] : memref<7x4xf32>
    linalg.yield %v : f32
  }
  return
}
