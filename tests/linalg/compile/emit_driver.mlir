// REQUIRES: tier0
// DHIR-CATEGORY: harness
// emit_driver.py derives the bufferized calling convention from the tensor
// signature: inputs, then results as trailing out-params, each a memref
// descriptor (two pointers, offset, sizes, row-major strides).
// RUN: %python %frontends/common/emit_driver.py %s --function two_io | FileCheck %s
// RUN: %python %frontends/common/emit_driver.py %s --function two_io --compare-on all --rtol 0 --atol 0 | FileCheck %s --check-prefix=ALL
// RUN: not %python %frontends/common/emit_driver.py %s 2>&1 | FileCheck %s --check-prefix=SEVERAL
// RUN: not %python %frontends/common/emit_driver.py %s --function dyn 2>&1 | FileCheck %s --check-prefix=DYN
// RUN: not %python %frontends/common/emit_driver.py %s --function bf16 2>&1 | FileCheck %s --check-prefix=ELEM
// RUN: not %python %frontends/common/emit_driver.py %s --function missing 2>&1 | FileCheck %s --check-prefix=MISSING

// CHECK: void two_io(float *, float *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t *, int64_t *, int64_t, int64_t, int64_t, float *, float *, int64_t, uint8_t *, uint8_t *, int64_t, int64_t, int64_t, int64_t, int64_t);
// CHECK-DAG: float *in0 = (float *)dh_read_raw(argv[1], ".in0.bin", sizeof(float), 12);
// CHECK-DAG: int64_t *in1 = (int64_t *)dh_read_raw(argv[1], ".in1.bin", sizeof(int64_t), 5);
// CHECK-DAG: float *want0 = (float *)dh_read_raw(argv[1], ".expected0.bin", sizeof(float), 1);
// CHECK-DAG: uint8_t *want1 = (uint8_t *)dh_read_raw(argv[1], ".expected1.bin", sizeof(uint8_t), 6);
// CHECK: two_io(in0, in0, 0, 4, 3, 3, 1, in1, in1, 0, 5, 1, out0, out0, 0, out1, out1, 0, 2, 3, 3, 1);
// CHECK: if (rank == 0) {
// CHECK-NEXT: bad += dh_compare(out0, want0, 1, 0.0001f, 0.0001f);
// CHECK-NEXT: dh_report_max_diff(0, out0, want0, 1, sizeof(float));
// CHECK-NEXT: bad += dh_compare_exact(out1, want1, sizeof(uint8_t), 6);
// CHECK: return dh_finish(rank, bad);

// ALL: if (1) {
// ALL-NEXT: bad += dh_compare(out0, want0, 1, 0.0f, 0.0f);

// SEVERAL: error: several functions in the module; pass --function
// DYN: error: tensor<?x4xf32> has a dynamic dimension; only static shapes are supported
// ELEM: error: tensor<4xbf16>: element type bf16 is not supported
// MISSING: error: {{.*}}: no @missing found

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
