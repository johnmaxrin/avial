// REQUIRES: tier0
// DHIR-CATEGORY: llvm-lowering
// A function keeps its visibility, its attributes and its arguments'
// attributes through std-to-dhir and dhir-to-mpi: the schedule carries them
// (funcAttrs, and attrs in each input). Before, the lowered function was
// public, without llvm.noalias and llvm.emit_c_interface, so no
// _mlir_ciface_ wrapper was made for a C caller.
// RUN: %dhir_opt %s --convert-std-to-dhir | FileCheck %s --check-prefix=SCHED
// RUN: %dhir_opt %s --dhir-attach-topology=config=%configs/system_config_1_cpu.json --dhir-pipeline="std-to-dhir dhir-to-mpi" | FileCheck %s --check-prefix=FUNC
// RUN: %dhir_opt %s --dhir-attach-topology="config=%configs/system_config_1_cpu.json mpi-impl=openmpi" --dhir-pipeline="std-to-dhir dhir-to-mpi lower-to-llvm" | FileCheck %s --check-prefix=LLVM

// SCHED: "dhir.schedule"() <{funcAttrs = {llvm.emit_c_interface, sym_visibility = "private"}, inputs = [{attrs = {llvm.noalias}, name = "arg0", type = memref<4xf32>}, {name = "arg1", type = memref<4xf32>}], scheduleName = "g"}>
// SCHED: "dhir.schedule"() <{inputs = [{name = "arg0", type = memref<4xf32>}], scheduleName = "h"}>

// FUNC-DAG: func.func private @g(%arg0: memref<4xf32> {llvm.noalias}, %arg1: memref<4xf32>) attributes {llvm.emit_c_interface} {
// FUNC-DAG: func.func @h(%arg0: memref<4xf32>) {

// LLVM-DAG: llvm.func @g(
// LLVM-DAG: llvm.func @_mlir_ciface_g(%arg0: !llvm.ptr {llvm.noalias}, %arg1: !llvm.ptr)
// LLVM-NOT: @_mlir_ciface_h
func.func private @g(%a: memref<4xf32> {llvm.noalias}, %b: memref<4xf32>) attributes {llvm.emit_c_interface} {
  memref.copy %a, %b : memref<4xf32> to memref<4xf32>
  return
}

func.func @h(%a: memref<4xf32>) {
  return
}
