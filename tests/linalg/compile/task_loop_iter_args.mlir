// REQUIRES: tier0
// DHIR-CATEGORY: negative-check
// convert-dhir-to-mpi rebuilds a schedule's task loop without iter_args, so it
// rejects a task loop that carries values, before it builds anything. (The
// dependence graph already rejects one whose results are used.) Before, the
// loop body's ops kept using the erased loop's arguments ("null operand
// found").
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%configs/system_config_1_cpu.json --dhir-pipeline="linalg-to-dhir std-to-dhir dhir-to-mpi" 2>&1 | FileCheck %s --implicit-check-not="null operand"

// CHECK: error: 'scf.for' op is the task loop of a dhir.schedule and carries values (iter_args), which convert-dhir-to-mpi does not support
// The check covers every task loop, not just the first.
func.func @f(%a: memref<8xf32>, %b: memref<8xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  scf.for %i = %c0 to %c4 step %c1 {
    linalg.copy ins(%b : memref<8xf32>) outs(%a : memref<8xf32>)
  }
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %c0) -> (index) {
    linalg.copy ins(%a : memref<8xf32>) outs(%b : memref<8xf32>)
    %n = arith.addi %acc, %c1 : index
    scf.yield %n : index
  }
  return
}
