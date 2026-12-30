// REQUIRES: tier0
// Preserve optional measurements separately from the target device table.
// RUN: split-file %s %t
// RUN: %dhir_opt %t/input.mlir %t/calibrated.json -o %t/attached.mlir
// RUN: FileCheck %s < %t/attached.mlir
// RUN: %dhir_opt %t/input.mlir %t/gpu.json | FileCheck %s --check-prefix=GPUS
// GPUS: dhir.node_profiles = [{bandwidth = 2.000000e+00 : f64}, {bandwidth = 2.000000e+00 : f64}, {bandwidth = 3.000000e+00 : f64}]
// GPUS-SAME: dhir.target_devices
// RUN: %dhir_opt %t/attached.mlir %config_4_cpu | FileCheck %s --check-prefix=RESET
// RUN: not %dhir_opt %t/input.mlir %t/conflict.json 2>&1 | FileCheck %s --check-prefix=CONFLICT
// RUN: not %dhir_opt %t/input.mlir %t/negative.json 2>&1 | FileCheck %s --check-prefix=NEGATIVE
// RUN: not %dhir_opt %t/input.mlir %t/unknown.json 2>&1 | FileCheck %s --check-prefix=UNKNOWN
// CHECK: dhir.machine = {
// CHECK-SAME: memory_bytes = 8589934592 : i64
// CHECK-SAME: dhir.network = {
// CHECK-SAME: dhir.node_profiles = [{R_strided_serial = 2.000000e+00 : f64
// CHECK-SAME: bandwidth = 1.000000e+00 : f64
// CHECK-SAME: h_parallel_entry = 0.000000e+00 : f64
// CHECK-SAME: network = {is_root = true}
// CHECK-SAME: dhir.target_devices
// CHECK-NOT: bandwidth
// RESET-NOT: dhir.machine
// RESET-NOT: dhir.node_profiles
// RESET-NOT: dhir.network
// RESET: dhir.target_devices
// CONFLICT: conflicting values for 'R_strided_serial'
// NEGATIVE: 'network.beta_seconds_per_byte' must be a finite non-negative number
// UNKNOWN: unknown key 'thread'

//--- input.mlir
module {}
//--- calibrated.json
{
  "cluster": {"world_size": 1, "node_ids": ["n"]},
  "machine": {"threads": 8, "memory_bytes": 8589934592},
  "network": {"barrier_seconds": 0.0, "bandwidth_byte_per_second": null},
  "nodes": {"n": {"cpu_arch": "x86_64", "gpus": [], "bandwidth": 1.0,
    "network": {"is_root": true}, "omp_entry_latency": 0.0,
    "compute_rate_dram_serial": 2.0, "compute_rate_strided_serial": 2.0}}
}
//--- conflict.json
{"cluster":{"world_size":1,"node_ids":["n"]},"nodes":{"n":{"gpus":[],"cpu_arch":"x86_64","compute_rate_dram_serial":1,"compute_rate_strided_serial":2}}}
//--- negative.json
{"cluster":{"world_size":1,"node_ids":["n"]},"nodes":{"n":{"gpus":[],"cpu_arch":"x86_64","network":{"beta_seconds_per_byte":-1}}}}
//--- unknown.json
{"cluster":{"world_size":1,"node_ids":["n"]},"nodes":{"n":{"gpus":[],"cpu_arch":"x86_64"}},"machine":{"thread":4}}
//--- gpu.json
{
  "cluster": {"world_size": 2, "node_ids": ["g", "c"]},
  "nodes": {
    "g": {"cpu_arch": "x86_64", "bandwidth": 2.0, "gpus": [{"id": 0, "arch": "sm_75"}, {"id": 1, "arch": "sm_75"}]},
    "c": {"cpu_arch": "x86_64", "bandwidth": 3.0, "gpus": []}
  }
}
