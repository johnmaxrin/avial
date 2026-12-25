// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// dhir.target_devices is verified wherever it comes from, so a hand-written
// topology that the DHIR passes cannot use is an error, not a crash.

// RUN: %dhir_opt %s --split-input-file --verify-diagnostics --allow-unregistered-dialect

// expected-error @below {{'dhir.target_devices' must be a non-empty array of #dlti.target_device_spec}}
module attributes {dhir.target_devices = []} {
}

// -----

// expected-error @below {{'dhir.target_devices' entry 0 is not a #dlti.target_device_spec}}
module attributes {dhir.target_devices = ["node0"]} {
}

// -----

// expected-error @below {{'dhir.target_devices' entry 0 needs a non-empty string "node_id"}}
module attributes {dhir.target_devices = [#dlti.target_device_spec<"type" = "node">]} {
}

// -----

// expected-error @below {{'dhir.target_devices' entry 1 repeats "node_id" "a"}}
module attributes {dhir.target_devices = [
    #dlti.target_device_spec<"arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "a", "gpu_count" = 0 : i32>,
    #dlti.target_device_spec<"arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "a", "gpu_count" = 0 : i32>]} {
}

// -----

// expected-error @below {{'dhir.target_devices' entry 0 needs a string "arch"}}
module attributes {dhir.target_devices = [#dlti.target_device_spec<"cost" = 1.0 : f32, "node_id" = "a", "gpu_count" = 0 : i32>]} {
}

// -----

// expected-error @below {{'dhir.target_devices' entry 0 needs a positive, finite float "cost"}}
module attributes {dhir.target_devices = [#dlti.target_device_spec<"arch" = "x86_64", "cost" = 1 : i32, "node_id" = "a", "gpu_count" = 0 : i32>]} {
}

// -----

// expected-error @below {{'dhir.target_devices' entry 0 needs a positive, finite float "cost"}}
module attributes {dhir.target_devices = [#dlti.target_device_spec<"arch" = "x86_64", "cost" = 0.0 : f32, "node_id" = "a", "gpu_count" = 0 : i32>]} {
}

// -----

// expected-error @below {{'dhir.target_devices' entry 0 needs a non-negative integer "gpu_count"}}
module attributes {dhir.target_devices = [#dlti.target_device_spec<"arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "a">]} {
}

// -----

// expected-error @below {{'dhir.target_devices' entry 0 has a "gpu_arch" that is not an array of 2 ("gpu_count") strings}}
module attributes {dhir.target_devices = [#dlti.target_device_spec<"arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "a", "gpu_count" = 2 : i32, "gpu_arch" = ["sm_80"]>]} {
}

// -----

// expected-error @below {{'dhir.target_devices' entry 0 has a "gpu_id" that is not an array of 1 ("gpu_count") integers}}
module attributes {dhir.target_devices = [#dlti.target_device_spec<"arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "a", "gpu_count" = 1 : i32, "gpu_arch" = ["sm_80"], "gpu_id" = ["0"]>]} {
}

// -----

func.func @f() {
  // expected-error @below {{'dhir.target_devices' belongs on a builtin.module}}
  "test.op"() {dhir.target_devices = []} : () -> ()
  return
}

// -----

// The minimal valid entry: the GPU arrays are optional.
module attributes {dhir.target_devices = [#dlti.target_device_spec<"arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "a", "gpu_count" = 0 : i32>]} {
}
