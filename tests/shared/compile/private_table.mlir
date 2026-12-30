// REQUIRES: tier0
// RUN: split-file %s %t
// RUN: %dhir_opt %t/read.mlir %configs/system_config_2_cpu.json --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s
// RUN: cat %t/read.mlir %t/leak.mlir | not %dhir_opt - %configs/system_config_2_cpu.json --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=LEAK

// A read-only private table can supply both tasks. Check every use of its
// symbol before excluding an alias with the caller's output.
// CHECK-LABEL: func.func @lookup(
// CHECK: memref.load
// CHECK: memref.load
// CHECK: call @dhir_comm_gather(
// LEAK: cannot establish safe delivery of output 0 across possibly aliased descriptors

//--- read.mlir
memref.global "private" constant @table : memref<8xi32> = dense<1>
func.func @lookup(%out: memref<8xi32>) {
  %table = memref.get_global @table : memref<8xi32>
  linalg.add ins(%table, %table : memref<8xi32>, memref<8xi32>) outs(%out : memref<8xi32>)
  return
}

//--- leak.mlir
func.func private @remember(memref<8xi32>)
func.func @capture() {
  %another = memref.get_global @table : memref<8xi32>
  func.call @remember(%another) : (memref<8xi32>) -> ()
  return
}
