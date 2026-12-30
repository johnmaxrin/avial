// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// The passes that need the cluster's devices say so when the module has none,
// once, and without printing the module.

// RUN: not %dhir_opt %s --dhir-pipeline="std-to-dhir dhir-to-mpi" 2>&1 | FileCheck %s --check-prefix=MPI --implicit-check-not="error:"
// RUN: not %dhir_opt %s --convert-std-to-dhir --convert-dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=MPI --implicit-check-not="error:"
// RUN: not %dhir_opt %s --convert-linalg-to-dhir 2>&1 | FileCheck %s --implicit-check-not="error:" --implicit-check-not="see current operation"
// RUN: not %dhir_opt %s --dhir-pipeline="affine-to-dhir std-to-dhir lower-replicate" 2>&1 | FileCheck %s --implicit-check-not="error:" --implicit-check-not="see current operation"

// MPI: error: lowering to MPI needs the cluster's devices in dhir.target_devices on the module (run dhir-attach-topology first)
// CHECK: error: the module has no cluster devices in 'dhir.target_devices' (run dhir-attach-topology first)

#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>

// std-to-dhir makes schedules only of functions that hold DHIR ops.
func.func @scheduled() {
  %task = "dhir.task"() <{operandSegmentSizes = array<i32: 0, 0, 0, 0>, outRanges = array<i64: 0, 0>, target = #node0}> ({
    "dhir.yield"() : () -> ()
  }) : () -> !dhir.taskref
  return
}

func.func @f(%a: memref<8xf32>, %b: memref<8xf32>) {
  linalg.add ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%b : memref<8xf32>)
  affine.for %i = 0 to 8 {
    %0 = affine.load %a[%i] : memref<8xf32>
    affine.store %0, %b[%i] : memref<8xf32>
  }
  return
}
