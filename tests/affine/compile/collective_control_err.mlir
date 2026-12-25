// REQUIRES: tier0
// RUN: not %dhir_opt %s %configs/system_config_2_cpu.json --std-to-dhir --dhir-to-mpi 2>&1 | FileCheck %s
// CHECK: error: 'dhir.all_disjoint' op cannot prove uniform control flow across MPI ranks
// A may-diverge loop can skip the vote entirely, even if every branch inside
// it is uniform. A result with no uses still denotes a collective.
func.func @resume(%a: memref<8xi32>, %b: memref<8xi32>, %count: memref<1xindex>) {
  %z = arith.constant 0 : index
  %s = arith.constant 1 : index
  %end = memref.load %count[%z] : memref<1xindex>
  scf.for %i = %z to %end step %s {
    %vote = "dhir.all_disjoint"(%a, %b) : (memref<8xi32>, memref<8xi32>) -> i1
  }
  return
}
