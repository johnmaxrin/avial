// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// The original interface accepts ops from unregistered dialects, as the driver
// always did; the pass pipeline interface is strict, as mlir-opt is.

// RUN: %dhir_opt %s %config_4_cpu | FileCheck %s
// RUN: not %dhir_opt %s 2>&1 | FileCheck %s --check-prefix=STRICT

// CHECK: "unknown.op"
// STRICT: error: operation being parsed with an unregistered dialect

func.func @f() {
  "unknown.op"() : () -> ()
  return
}
