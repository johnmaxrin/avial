// REQUIRES: tier0
// DHIR-CATEGORY: negative-check
// convert-std-to-dhir turns every function into a dhir.schedule, except
// declarations and helpers: functions the module refers to, by any symbol
// use, that hold no DHIR op. Before, only func.call counted as a use, so a
// helper used through func.constant became a schedule; and an op with a
// `task` attribute went down an unfinished path that built a dhir.task
// without its required ranges (an assertion, or invalid IR). There is no
// such path now: the op is converted like any other.
// RUN: %dhir_opt %s --convert-std-to-dhir | FileCheck %s

// CHECK-LABEL: func.func @helper(
// CHECK-NOT:   dhir.schedule
// CHECK-LABEL: "dhir.schedule"
// CHECK-SAME:    scheduleName = "main"
// CHECK:         func.constant @helper
// CHECK:         memref.store %{{.*}}, %arg0[%{{.*}}] {task} : memref<4xf32>
// CHECK-NOT:     dhir.task
// CHECK:         "dhir.yield"
func.func @helper(%a: memref<4xf32>) {
  return
}

func.func @main(%a: memref<4xf32>) {
  %f = func.constant @helper : (memref<4xf32>) -> ()
  func.call_indirect %f(%a) : (memref<4xf32>) -> ()
  %c0 = arith.constant 0 : index
  %v = arith.constant 1.0 : f32
  memref.store %v, %a[%c0] {task} : memref<4xf32>
  return
}
