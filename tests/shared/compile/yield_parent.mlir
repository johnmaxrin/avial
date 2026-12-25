// REQUIRES: tier0
// DHIR-CATEGORY: negative-check
// dhir.yield terminates the bodies of DHIR ops only. Before, it verified as
// the terminator of any region, e.g. of a func.func.
// RUN: not %dhir_opt %s 2>&1 | FileCheck %s

// CHECK: error: 'dhir.yield' op expects parent op to be one of 'dhir.task, dhir.schedule, dhir.replicate, dhir.converge, dhir.if_disjoint'
func.func @f() {
  "dhir.yield"() : () -> ()
}
