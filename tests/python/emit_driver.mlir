// REQUIRES: tier0, filecheck
// DHIR-CATEGORY: Python tools (emit_driver.py)
// emit_driver.py derives the bufferized calling convention from the tensor
// signature: inputs, then results as trailing out-params, each a memref
// descriptor (two pointers, offset, sizes, row-major strides).
// RUN: %python %frontends/common/emit_driver.py %s --function two_io | FileCheck %s
// RUN: %python %frontends/common/emit_driver.py %s --function two_io --compare-on all --rtol 0 --atol 0 | FileCheck %s --check-prefix=ALL
// RUN: not %python %frontends/common/emit_driver.py %s 2>&1 | FileCheck %s --check-prefix=SEVERAL
// RUN: not %python %frontends/common/emit_driver.py %s --function dyn 2>&1 | FileCheck %s --check-prefix=DYN
// RUN: not %python %frontends/common/emit_driver.py %s --function bf16 2>&1 | FileCheck %s --check-prefix=ELEM
// RUN: not %python %frontends/common/emit_driver.py %s --function missing 2>&1 | FileCheck %s --check-prefix=MISSING
// RUN: %python %frontends/common/emit_driver.py %s --function wide | FileCheck %s --check-prefix=WIDE
// RUN: not %python %frontends/common/emit_driver.py %s --function index 2>&1 | FileCheck %s --check-prefix=INDEX
// RUN: not %python %frontends/common/emit_driver.py %s --function encoded 2>&1 | FileCheck %s --check-prefix=ENC
// RUN: not %python %frontends/common/emit_driver.py %s --function scalar 2>&1 | FileCheck %s --check-prefix=SCALAR
// RUN: not %python %frontends/common/emit_driver.py %s --function my-model 2>&1 | FileCheck %s --check-prefix=NAME
// RUN: not %python %frontends/common/emit_driver.py %s --function commented 2>&1 | FileCheck %s --check-prefix=COMMENTED
// RUN: not %python %frontends/common/emit_driver.py %s --function two_io --atol nan 2>&1 | FileCheck %s --check-prefix=TOL
// RUN: %python %frontends/common/emit_driver.py %s --function two_io --bench 5 --warmup 2 | FileCheck %s --check-prefix=BENCH
// RUN: not %python %frontends/common/emit_driver.py %s --function two_io --bench 0 2>&1 | FileCheck %s --check-prefix=BENCH0
// RUN: not %python %frontends/common/emit_driver.py %s --function two_io --warmup 2 2>&1 | FileCheck %s --check-prefix=WARMUP

// CHECK-NOT: MPI_Wtime
// CHECK: void two_io(float *, float *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t *, int64_t *, int64_t, int64_t, int64_t, float *, float *, int64_t, uint8_t *, uint8_t *, int64_t, int64_t, int64_t, int64_t, int64_t);
// CHECK-DAG: float *in0 = (float *)dh_read_raw(argv[1], ".in0.bin", sizeof(float), 12);
// CHECK-DAG: int64_t *in1 = (int64_t *)dh_read_raw(argv[1], ".in1.bin", sizeof(int64_t), 5);
// CHECK-DAG: float *want0 = (float *)dh_read_raw(argv[1], ".expected0.bin", sizeof(float), 1);
// CHECK-DAG: uint8_t *want1 = (uint8_t *)dh_read_raw(argv[1], ".expected1.bin", sizeof(uint8_t), 6);
// CHECK: two_io(in0, in0, 0, 4, 3, 3, 1, in1, in1, 0, 5, 1, out0, out0, 0, out1, out1, 0, 2, 3, 3, 1);
// CHECK: if (dh_is_result_root(rank)) {
// CHECK-NEXT: bad += dh_compare(out0, want0, 1, 0.0001f, 0.0001f);
// CHECK-NEXT: dh_report_max_diff(0, out0, want0, 1, sizeof(float));
// CHECK-NEXT: bad += dh_compare_exact(out1, want1, sizeof(uint8_t), 6);
// CHECK-NOT: dh_bench
// CHECK: return dh_finish(rank, bad);

// ALL: if (1) {
// ALL-NEXT: bad += dh_compare(out0, want0, 1, 0.0f, 0.0f);

// --bench: the first call is timed and checked, then 2 warm-up calls, then the
// profiler (if linked) is reset and 5 calls are timed.
// BENCH: MPI_Barrier(MPI_COMM_WORLD);
// BENCH-NEXT: double first_start = MPI_Wtime();
// BENCH-NEXT: two_io(in0, in0, 0, 4, 3, 3, 1, in1, in1, 0, 5, 1, out0, out0, 0, out1, out1, 0, 2, 3, 3, 1);
// BENCH-NEXT: double first_ms = (MPI_Wtime() - first_start) * 1e3;
// BENCH: bad += dh_compare_exact(out1, want1, sizeof(uint8_t), 6);
// BENCH-NEXT: }
// BENCH-NEXT: for (int w = 0; w < 2; w++)
// BENCH-NEXT: two_io(in0, in0, 0, 4, 3, 3, 1, in1, in1, 0, 5, 1, out0, out0, 0, out1, out1, 0, 2, 3, 3, 1);
// BENCH-NEXT: dh_bench_t bench;
// BENCH-NEXT: dh_bench_begin(&bench, first_ms);
// BENCH-NEXT: for (int it = 0; it < 5; it++) {
// BENCH-NEXT: double start = MPI_Wtime();
// BENCH-NEXT: two_io(in0, in0, 0, 4, 3, 3, 1, in1, in1, 0, 5, 1, out0, out0, 0, out1, out1, 0, 2, 3, 3, 1);
// BENCH-NEXT: dh_bench_add(&bench, (MPI_Wtime() - start) * 1e3);
// BENCH-NEXT: }
// BENCH-NEXT: dh_bench_end(rank, &bench);
// BENCH: return dh_finish(rank, bad);
// BENCH0: error: --bench 0 is not a positive number of calls
// WARMUP: error: --warmup needs --bench

// SEVERAL: error: several functions in the module; pass --function
// DYN: error: tensor<?x4xf32> has a dynamic dimension; only static shapes are supported
// ELEM: error: tensor<4xbf16>: element type bf16 is not supported
// MISSING: error: {{.*}}: no @missing found
// INDEX: error: tensor<4xindex>: element type index is not supported
// ENC: error: tensor<4xf32, "enc"> has an encoding; only plain tensors are supported
// SCALAR: error: i64 is not a tensor; the entry function must take and return only tensors
// NAME: error: @"my-model" is not a C identifier
// COMMENTED: error: {{.*}}: no @commented found
// TOL: error: --atol nan is not a finite, non-negative number

// A result with an attribute, a 0-d result, f64 and narrow integers.
// WIDE: void wide(double *, double *, int64_t, int64_t, int64_t, int32_t *, int32_t *, int64_t, int64_t, int64_t, int64_t, int64_t, double *, double *, int64_t, int64_t, int64_t, int8_t *, int8_t *, int64_t, int16_t *, int16_t *, int64_t, int64_t, int64_t, int64_t, int64_t);
// WIDE: bad += dh_compare_f64(out0, want0, 2, 0.0001, 0.0001);
// WIDE-NEXT: dh_report_max_diff(0, out0, want0, 2, sizeof(double));
// WIDE-NEXT: bad += dh_compare_exact(out1, want1, sizeof(int8_t), 1);
// WIDE-NEXT: bad += dh_compare_exact(out2, want2, sizeof(int16_t), 4);

// Not an entry function: commented out.
// func.func @commented(%x: tensor<4xf32>) -> tensor<4xf32>

func.func @two_io(%x: tensor<4x3xf32>, %ids: tensor<5xi64>) -> (tensor<f32>, tensor<2x3xi1>) {
  %c = arith.constant dense<0.0> : tensor<f32>
  %m = arith.constant dense<true> : tensor<2x3xi1>
  return %c, %m : tensor<f32>, tensor<2x3xi1>
}

func.func @dyn(%x: tensor<?x4xf32>) -> tensor<?x4xf32> {
  return %x : tensor<?x4xf32>
}

func.func @bf16(%x: tensor<4xbf16>) -> tensor<4xbf16> {
  return %x : tensor<4xbf16>
}

func.func @wide(%x: tensor<2xf64>, %n: tensor<2x3xi32>) -> (tensor<2xf64> {test.attr}, tensor<i8>, tensor<2x2xi16>) {
  %b = arith.constant dense<0> : tensor<i8>
  %w = arith.constant dense<0> : tensor<2x2xi16>
  return %x, %b, %w : tensor<2xf64>, tensor<i8>, tensor<2x2xi16>
}

func.func @index(%x: tensor<4xindex>) -> tensor<4xindex> {
  return %x : tensor<4xindex>
}

func.func @encoded(%x: tensor<4xf32, "enc">) -> tensor<4xf32, "enc"> {
  return %x : tensor<4xf32, "enc">
}

func.func @scalar(%x: tensor<4xf32>, %n: i64) -> tensor<4xf32> {
  return %x : tensor<4xf32>
}

func.func @"my-model"(%x: tensor<4xf32>) -> tensor<4xf32> {
  return %x : tensor<4xf32>
}
