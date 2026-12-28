// REQUIRES: tier0
// DHIR-CATEGORY: frontend
// dhir-opt reads TOSA as torch-mlir writes it (this is the mlp of frontends/torch/models.py, with one value for all
// weights of a tensor), and MLIR's passes, as frontends/tosa/export.py runs them, turn it into linalg on tensors
// with no op of TOSA left. The exporter runs these passes in torch-mlir's bindings, which are built from another
// version of LLVM. This test shows that dhir-opt reads the same TOSA, and that its own build of the passes lowers
// all of it.
// RUN: %dhir_opt %s --pass-pipeline='builtin.module(func.func(tosa-to-arith,tosa-to-scf,tosa-optional-decompositions,tosa-to-linalg-named,tosa-to-linalg,tosa-to-tensor,tosa-to-arith,canonicalize))' | FileCheck %s --implicit-check-not=tosa.

// CHECK-LABEL: func.func @mlp
// CHECK-SAME:    (%[[X:.*]]: tensor<6x8xf32>) -> tensor<6x8xf32>
// CHECK:         %[[X3:.*]] = tensor.expand_shape %[[X]] {{.*}} : tensor<6x8xf32> into tensor<1x6x8xf32>
// CHECK:         %[[M0:.*]] = linalg.batch_matmul ins(%[[X3]], %{{.*}} : tensor<1x6x8xf32>, tensor<1x8x16xf32>)
// CHECK:         %[[H:.*]] = tensor.collapse_shape %[[M0]] {{.*}} : tensor<1x6x16xf32> into tensor<6x16xf32>
// CHECK:         %[[A0:.*]] = linalg.generic {{.*}} ins(%[[H]], %{{.*}} : tensor<6x16xf32>, tensor<1x16xf32>)
// CHECK:           arith.addf
// CHECK:         linalg.generic {{.*}} ins(%[[A0]] : tensor<6x16xf32>)
// CHECK:           arith.minimumf
// CHECK:           arith.maximumf
// CHECK:         %[[M1:.*]] = linalg.batch_matmul {{.*}} -> tensor<1x6x8xf32>
// CHECK:         %[[Y:.*]] = tensor.collapse_shape %[[M1]] {{.*}} : tensor<1x6x8xf32> into tensor<6x8xf32>
// CHECK:         %[[R:.*]] = linalg.generic {{.*}} ins(%[[Y]], %{{.*}} : tensor<6x8xf32>, tensor<1x8xf32>)
// CHECK:           arith.addf
// CHECK:         return %[[R]] : tensor<6x8xf32>

func.func @mlp(%arg0: tensor<6x8xf32>) -> tensor<6x8xf32> {
  %0 = "tosa.const"() <{values = dense<0.000000e+00> : tensor<1xf32>}> : () -> tensor<1xf32>
  %1 = tosa.const_shape  {values = dense<[1, 6, 8]> : tensor<3xindex>} : () -> !tosa.shape<3>
  %2 = tosa.const_shape  {values = dense<[6, 16]> : tensor<2xindex>} : () -> !tosa.shape<2>
  %3 = tosa.const_shape  {values = dense<[1, 6, 16]> : tensor<3xindex>} : () -> !tosa.shape<3>
  %4 = tosa.const_shape  {values = dense<[6, 8]> : tensor<2xindex>} : () -> !tosa.shape<2>
  %5 = "tosa.const"() <{values = dense<2.500000e-01> : tensor<1x8x16xf32>}> : () -> tensor<1x8x16xf32>
  %6 = "tosa.const"() <{values = dense<1.250000e-01> : tensor<1x16xf32>}> : () -> tensor<1x16xf32>
  %7 = "tosa.const"() <{values = dense<5.000000e-01> : tensor<1x16x8xf32>}> : () -> tensor<1x16x8xf32>
  %8 = "tosa.const"() <{values = dense<7.500000e-01> : tensor<1x8xf32>}> : () -> tensor<1x8xf32>
  %9 = tosa.reshape %arg0, %1 : (tensor<6x8xf32>, !tosa.shape<3>) -> tensor<1x6x8xf32>
  %10 = tosa.matmul %9, %5, %0, %0 : (tensor<1x6x8xf32>, tensor<1x8x16xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x16xf32>
  %11 = tosa.reshape %10, %2 : (tensor<1x6x16xf32>, !tosa.shape<2>) -> tensor<6x16xf32>
  %12 = tosa.add %11, %6 : (tensor<6x16xf32>, tensor<1x16xf32>) -> tensor<6x16xf32>
  %13 = tosa.clamp %12 {max_val = 3.40282347E+38 : f32, min_val = 0.000000e+00 : f32} : (tensor<6x16xf32>) -> tensor<6x16xf32>
  %14 = tosa.reshape %13, %3 : (tensor<6x16xf32>, !tosa.shape<3>) -> tensor<1x6x16xf32>
  %15 = tosa.matmul %14, %7, %0, %0 : (tensor<1x6x16xf32>, tensor<1x16x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %16 = tosa.reshape %15, %4 : (tensor<1x6x8xf32>, !tosa.shape<2>) -> tensor<6x8xf32>
  %17 = tosa.add %16, %8 : (tensor<6x8xf32>, tensor<1x8xf32>) -> tensor<6x8xf32>
  return %17 : tensor<6x8xf32>
}
