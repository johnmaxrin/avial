// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// Function declarations (external functions the schedules call) are left as
// they are, whether or not they return values, and lower to LLVM calls.

// RUN: %dhir_opt %s --convert-std-to-dhir | FileCheck %s
// RUN: %dhir_opt %s --dhir-attach-topology="config=%config_4_cpu mpi-impl=openmpi" --dhir-pipeline="std-to-dhir dhir-to-mpi lower-to-llvm" | FileCheck %s --check-prefix=LLVM

// CHECK: func.func private @ext(memref<4xf32>)
// CHECK: func.func private @rtclock() -> f64
// CHECK: "dhir.schedule"
// CHECK: call @ext(
// CHECK: call @rtclock()

// LLVM: llvm.func @ext(
// LLVM: llvm.func @rtclock() -> f64
// LLVM: llvm.call @ext(
// LLVM: llvm.call @rtclock()

func.func private @ext(memref<4xf32>)
func.func private @rtclock() -> f64
func.func @f(%a: memref<4xf32>) {
  call @ext(%a) : (memref<4xf32>) -> ()
  %t = call @rtclock() : () -> f64
  return
}
