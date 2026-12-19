// REQUIRES: tier0
// DHIR-CATEGORY: mpi-lowering
// dhir-to-mpi's constant strings of the cluster's topology are named
// __dhir_node_str_<i> and __dhir_arch_str_<i>, so a user's @node_str_0 is
// left alone. They and the runtime's buildRankNodeMaps declaration are shared
// by the module's schedules; any other symbol of those names is an error.
// Before, a user's @node_str_0 became node 0's host name, and a user's
// llvm.func @buildRankNodeMaps gave "redefinition of symbol".
// RUN: split-file %s %t
// RUN: %dhir_opt %t/user_global.mlir %configs/system_config_1_cpu.json --linalg-to-dhir --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=GLOBAL
// RUN: %dhir_opt %t/two_schedules.mlir %configs/system_config_1_cpu.json --linalg-to-dhir --std-to-dhir --dhir-to-mpi > %t/two.out
// RUN: FileCheck %s --check-prefix=SHARED_GLOBAL --implicit-check-not="constant @__dhir_node_str_0(" < %t/two.out
// RUN: FileCheck %s --check-prefix=SHARED_DECL --implicit-check-not="func.func private @buildRankNodeMaps(" < %t/two.out
// RUN: not %dhir_opt %t/user_func.mlir %configs/system_config_1_cpu.json --linalg-to-dhir --std-to-dhir --dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=FUNC
// RUN: not %dhir_opt %t/dhir_global.mlir %configs/system_config_1_cpu.json --linalg-to-dhir --std-to-dhir --dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=DHIR_GLOBAL

// GLOBAL-DAG: llvm.mlir.global internal constant @__dhir_node_str_0("node0\00")
// GLOBAL-DAG: llvm.mlir.global internal constant @__dhir_arch_str_0("x86_64\00")
// GLOBAL-DAG: llvm.mlir.global internal constant @node_str_0("evil\00")
// GLOBAL:     llvm.mlir.addressof @__dhir_node_str_0
// GLOBAL-NOT: llvm.mlir.addressof @node_str_0

// SHARED_GLOBAL: llvm.mlir.global internal constant @__dhir_node_str_0(
// SHARED_DECL: func.func private @buildRankNodeMaps(

// FUNC: error: the module already has a symbol 'buildRankNodeMaps' that is not a func.func declaration of type '(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()', the DHIR runtime function the lowered schedule calls
// FUNC: note: the existing symbol

// DHIR_GLOBAL: error: the module already has a symbol '__dhir_node_str_0', which dhir-to-mpi needs for a constant string of the cluster's topology
// DHIR_GLOBAL: note: the existing symbol

//--- user_global.mlir
llvm.mlir.global internal constant @node_str_0("evil\00") {addr_space = 0 : i32}
func.func @add(%a: memref<8xf32>, %b: memref<8xf32>, %o: memref<8xf32>) {
  linalg.add ins(%a, %b : memref<8xf32>, memref<8xf32>) outs(%o : memref<8xf32>)
  return
}

//--- two_schedules.mlir
func.func @add(%a: memref<8xf32>, %b: memref<8xf32>, %o: memref<8xf32>) {
  linalg.add ins(%a, %b : memref<8xf32>, memref<8xf32>) outs(%o : memref<8xf32>)
  return
}
func.func @mul(%a: memref<8xf32>, %b: memref<8xf32>, %o: memref<8xf32>) {
  linalg.mul ins(%a, %b : memref<8xf32>, memref<8xf32>) outs(%o : memref<8xf32>)
  return
}

//--- user_func.mlir
llvm.func @buildRankNodeMaps(!llvm.ptr, !llvm.ptr, !llvm.ptr)
func.func @add(%a: memref<8xf32>, %b: memref<8xf32>, %o: memref<8xf32>) {
  linalg.add ins(%a, %b : memref<8xf32>, memref<8xf32>) outs(%o : memref<8xf32>)
  return
}

//--- dhir_global.mlir
llvm.mlir.global internal constant @__dhir_node_str_0("other\00") {addr_space = 0 : i32}
func.func @add(%a: memref<8xf32>, %b: memref<8xf32>, %o: memref<8xf32>) {
  linalg.add ins(%a, %b : memref<8xf32>, memref<8xf32>) outs(%o : memref<8xf32>)
  return
}
