// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// "gpu_count" must be an index or a signless integer of 2 to 64 bits, and
// fit the runtime's i32: the passes read it with IntegerAttr::getInt, which
// asserts on a wider value that does not fit an int64_t. Before,
// a ui32 count passed the verifier (and asserted in getInt with assertions on;
// without them it was read as is), an i1 `1` read as -1 (a node without
// GPUs to deviceHasGpus, though its gpu_arch had one entry), and 2^32 was
// truncated in the runtime's node table. An unsigned repId is rejected the
// same way (dhir.task's verifier).
// RUN: split-file %s %t
// RUN: %dhir_opt %t/bad.mlir --split-input-file --verify-diagnostics
// RUN: %dhir_opt %t/good.mlir --dhir-attach-topology="config=%configs/system_config_1_cpu.json" --verify-each | FileCheck %s --check-prefix=GOOD
// RUN: %dhir_opt %t/lower.mlir --convert-std-to-dhir --convert-dhir-to-mpi | FileCheck %s --check-prefix=LOWER

// GOOD: module
// The node table's gpu_count field (an i32) is 5 for the index count.
// LOWER-LABEL: func.func @f(
// LOWER:         llvm.mlir.constant(5 : i32) : i32
// LOWER-NEXT:    llvm.store

//--- bad.mlir
// expected-error @below {{'dhir.target_devices' entry 0 needs a non-negative integer "gpu_count" (signless or index, at most 2^31 - 1)}}
module attributes {dhir.target_devices = [#dlti.target_device_spec<"arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "a", "gpu_count" = 1 : ui32, "gpu_arch" = ["sm_61"]>]} {
}

// -----

// expected-error @below {{'dhir.target_devices' entry 0 needs a non-negative integer "gpu_count" (signless or index, at most 2^31 - 1)}}
module attributes {dhir.target_devices = [#dlti.target_device_spec<"arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "a", "gpu_count" = 1 : i1>]} {
}

// -----

// expected-error @below {{'dhir.target_devices' entry 0 needs a non-negative integer "gpu_count" (signless or index, at most 2^31 - 1)}}
module attributes {dhir.target_devices = [#dlti.target_device_spec<"arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "a", "gpu_count" = 4294967296 : i64>]} {
}

// -----

// expected-error @below {{'dhir.target_devices' entry 0 needs a non-negative integer "gpu_count" (signless or index, at most 2^31 - 1)}}
module attributes {dhir.target_devices = [#dlti.target_device_spec<"arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "a", "gpu_count" = 1 : si32>]} {
}

// -----

// Rejected by its type, although 1 fits: an i128 can hold values getInt
// cannot read.
// expected-error @below {{'dhir.target_devices' entry 0 needs a non-negative integer "gpu_count" (signless or index, at most 2^31 - 1)}}
module attributes {dhir.target_devices = [#dlti.target_device_spec<"arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "a", "gpu_count" = 1 : i128>]} {
}

//--- good.mlir
// Accepted: index, i8, i64 (the config's own nodes replace these, after they
// verify).
module attributes {dhir.target_devices = [
    #dlti.target_device_spec<"arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "a", "gpu_count" = 1 : index, "gpu_arch" = ["sm_61"]>,
    #dlti.target_device_spec<"arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "b", "gpu_count" = 2 : i8, "gpu_arch" = ["sm_61", "sm_61"]>,
    #dlti.target_device_spec<"arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "c", "gpu_count" = 0 : i64>]} {
}

//--- lower.mlir
#a = #dlti.target_device_spec<"arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "a", "gpu_count" = 5 : index>
module attributes {dhir.target_devices = [#a]} {
  func.func @f() {
    %task = "dhir.task"() <{operandSegmentSizes = array<i32: 0, 0, 0, 0>, outRanges = array<i64: 0, 0>, target = #a}> ({
      "dhir.yield"() : () -> ()
    }) : () -> !dhir.taskref
    return
  }
}
