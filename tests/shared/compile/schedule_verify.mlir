// REQUIRES: tier0
// DHIR-CATEGORY: negative-check
// dhir.schedule's verifier ties its `inputs` attribute to its block's
// arguments: one {type, name} dictionary per argument, of the argument's
// type. convert-dhir-to-mpi relies on that, and on each schedule's name being
// free for the function it becomes. Before, these schedules verified and the
// lowering read past the end of the arguments or cast<> crashed.
// RUN: split-file %s %t
// RUN: %dhir_opt %t/ok.mlir --convert-dhir-to-mpi | FileCheck %s --check-prefix=OK
// RUN: not %dhir_opt %t/fewer_inputs.mlir 2>&1 | FileCheck %s --check-prefix=FEWER
// RUN: not %dhir_opt %t/not_dict.mlir 2>&1 | FileCheck %s --check-prefix=NOT_DICT
// RUN: not %dhir_opt %t/no_type.mlir 2>&1 | FileCheck %s --check-prefix=NO_TYPE
// RUN: not %dhir_opt %t/wrong_type.mlir 2>&1 | FileCheck %s --check-prefix=WRONG_TYPE
// RUN: not %dhir_opt %t/unknown_key.mlir 2>&1 | FileCheck %s --check-prefix=UNKNOWN_KEY
// RUN: not %dhir_opt %t/bad_name.mlir 2>&1 | FileCheck %s --check-prefix=BAD_NAME
// RUN: not %dhir_opt %t/bad_attrs.mlir 2>&1 | FileCheck %s --check-prefix=BAD_ATTRS
// RUN: not %dhir_opt %t/empty_name.mlir 2>&1 | FileCheck %s --check-prefix=EMPTY_NAME
// RUN: not %dhir_opt %t/duplicate.mlir --convert-dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=DUPLICATE
// RUN: not %dhir_opt %t/symbol.mlir --convert-dhir-to-mpi 2>&1 | FileCheck %s --check-prefix=SYMBOL

// OK-LABEL: func.func @s(%arg0: memref<4xf32>, %arg1: i32)
// FEWER: error: 'dhir.schedule' op has 0 entries in 'inputs' but its body has 1 arguments
// NOT_DICT: error: 'dhir.schedule' op 'inputs' entry 0 is not a dictionary
// NO_TYPE: error: 'dhir.schedule' op 'inputs' entry 1 needs a type attribute 'type'
// WRONG_TYPE: error: 'dhir.schedule' op 'inputs' entry 0 has type 'memref<8xf32>' but the body's argument 0 has type 'memref<4xf32>'
// UNKNOWN_KEY: error: 'dhir.schedule' op 'inputs' entry 0 has an unknown key 'size' (expected 'type' and, optionally, 'name' and 'attrs')
// BAD_NAME: error: 'dhir.schedule' op 'inputs' entry 0 has a 'name' that is not a string
// BAD_ATTRS: error: 'dhir.schedule' op 'inputs' entry 0 has 'attrs' that are not a dictionary
// EMPTY_NAME: error: 'dhir.schedule' op needs a non-empty 'scheduleName'
// DUPLICATE: error: another dhir.schedule is named 's', so they would lower to two functions of one name
// DUPLICATE: note: the other schedule
// SYMBOL: error: dhir.schedule 's' would lower to a function of the name of an existing 'func.func'
// SYMBOL: note: the existing symbol

//--- ok.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0]} {
  "dhir.schedule"() <{inputs = [{name = "a", type = memref<4xf32>}, {type = i32}], scheduleName = "s"}> ({
  ^bb0(%a: memref<4xf32>, %n: i32):
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

//--- fewer_inputs.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0]} {
  "dhir.schedule"() <{inputs = [], scheduleName = "s"}> ({
  ^bb0(%a: memref<4xf32>):
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

//--- not_dict.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0]} {
  "dhir.schedule"() <{inputs = [1 : i32], scheduleName = "s"}> ({
  ^bb0(%a: i32):
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

//--- no_type.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0]} {
  "dhir.schedule"() <{inputs = [{type = memref<4xf32>}, {name = "b"}], scheduleName = "s"}> ({
  ^bb0(%a: memref<4xf32>, %b: memref<4xf32>):
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

//--- wrong_type.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0]} {
  "dhir.schedule"() <{inputs = [{type = memref<8xf32>}], scheduleName = "s"}> ({
  ^bb0(%a: memref<4xf32>):
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

//--- unknown_key.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0]} {
  "dhir.schedule"() <{inputs = [{type = memref<4xf32>, size = 4 : i64}], scheduleName = "s"}> ({
  ^bb0(%a: memref<4xf32>):
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

//--- bad_name.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0]} {
  "dhir.schedule"() <{inputs = [{type = memref<4xf32>, name = 0 : i32}], scheduleName = "s"}> ({
  ^bb0(%a: memref<4xf32>):
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

//--- bad_attrs.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0]} {
  "dhir.schedule"() <{inputs = [{type = memref<4xf32>, attrs = [1 : i32]}], scheduleName = "s"}> ({
  ^bb0(%a: memref<4xf32>):
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

//--- empty_name.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0]} {
  "dhir.schedule"() <{inputs = [{type = memref<4xf32>}], scheduleName = ""}> ({
  ^bb0(%a: memref<4xf32>):
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

//--- duplicate.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0]} {
  "dhir.schedule"() <{inputs = [], scheduleName = "s"}> ({
    "dhir.yield"() : () -> ()
  }) : () -> ()
  "dhir.schedule"() <{inputs = [], scheduleName = "s"}> ({
    "dhir.yield"() : () -> ()
  }) : () -> ()
}

//--- symbol.mlir
#node0 = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#node0]} {
  func.func private @s(i32)
  "dhir.schedule"() <{inputs = [], scheduleName = "s"}> ({
    "dhir.yield"() : () -> ()
  }) : () -> ()
}
