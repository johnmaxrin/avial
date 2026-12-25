// REQUIRES: tier0
// DHIR-CATEGORY: gpu-kernels
// A cf.assert in a GPU task (torch-mlir's index bounds checks) runs in the
// kernel: convert-parallel-loops-to-gpu does not move an op that writes
// memory it cannot name, so dhir-map-gpu-tasks first wraps it in an
// scf.execute_region. The device lowering turns it into __assertfail.

// RUN: %dhir_opt %s %config_1_gpu --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s
// CHECK-LABEL: func.func @check_index(
// CHECK-NOT:     scf.parallel
// CHECK-NOT:     cf.assert
// CHECK:         gpu.launch_func
// CHECK:       gpu.module @check_index_kernel
// CHECK:         @assert_message_0("index must be larger or equal to 0\00")
// CHECK:         llvm.func @__assertfail(

// RUN: %dhir_opt %s %config_1_gpu --mpi-impl=mpich --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi --lower-to-llvm | FileCheck %s --check-prefix=PTX
// PTX: gpu.binary @check_index_kernel {{.*}}__assertfail

#id = affine_map<(d0, d1) -> (d0, d1)>
func.func @check_index(%idx: memref<4x8xi64>, %o: memref<4x8xf32>) {
  %c0 = arith.constant 0 : i64
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%idx : memref<4x8xi64>) outs(%o : memref<4x8xf32>) {
  ^bb0(%i: i64, %out: f32):
    %ok = arith.cmpi sge, %i, %c0 : i64
    cf.assert %ok, "index must be larger or equal to 0"
    %f = arith.sitofp %i : i64 to f32
    linalg.yield %f : f32
  }
  return
}
