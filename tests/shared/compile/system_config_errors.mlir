// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// A system config of the wrong shape or with impossible values is a diagnostic.

// RUN: rm -rf %t && mkdir -p %t

// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t 2>&1 | FileCheck %s --check-prefix=OPEN --implicit-check-not="see current operation"

// RUN: echo '[]' > %t/array.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/array.json 2>&1 | FileCheck %s --check-prefix=NO_CLUSTER

// RUN: echo '{"cluster": {"world_size": 1, "node_ids": []}}' > %t/no_nodes.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/no_nodes.json 2>&1 | FileCheck %s --check-prefix=NO_NODES

// RUN: echo '{"cluster": {"world_size": "1", "node_ids": []}, "nodes": {}}' > %t/world_size.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/world_size.json 2>&1 | FileCheck %s --check-prefix=WORLD_SIZE

// RUN: echo '{"cluster": {"world_size": 1, "node_ids": [0]}, "nodes": {}}' > %t/node_ids.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/node_ids.json 2>&1 | FileCheck %s --check-prefix=NODE_IDS

// RUN: echo '{"cluster": {"world_size": 1, "node_ids": ["a"]}, "nodes": {}}' > %t/unknown.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/unknown.json 2>&1 | FileCheck %s --check-prefix=UNKNOWN

// RUN: echo '{"cluster": {"world_size": 1, "node_ids": ["a"]}, "nodes": {"a": {"gpus": []}}}' > %t/cpu_arch.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/cpu_arch.json 2>&1 | FileCheck %s --check-prefix=CPU_ARCH

// RUN: echo '{"cluster": {"world_size": 1, "node_ids": ["a"]}, "nodes": {"a": {"cpu_arch": "x86_64", "gpus": [], "cost": null}}}' > %t/cost.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/cost.json 2>&1 | FileCheck %s --check-prefix=COST

// RUN: echo '{"cluster": {"world_size": 1, "node_ids": ["a"]}, "nodes": {"a": {"cpu_arch": "x86_64", "gpus": [{"id": 0}]}}}' > %t/gpu.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/gpu.json 2>&1 | FileCheck %s --check-prefix=GPU

// RUN: echo '{"cluster": {"world_size": 0, "node_ids": []}, "nodes": {}}' > %t/empty.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/empty.json 2>&1 | FileCheck %s --check-prefix=NODE_IDS

// RUN: echo '{"cluster": {"world_size": 2, "node_ids": ["a", "a"]}, "nodes": {"a": {"cpu_arch": "x86_64", "gpus": []}}}' > %t/twice.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/twice.json 2>&1 | FileCheck %s --check-prefix=TWICE

// RUN: echo '{"cluster": {"world_size": 4, "node_ids": ["a"]}, "nodes": {"a": {"cpu_arch": "x86_64", "gpus": []}}}' > %t/size.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/size.json 2>&1 | FileCheck %s --check-prefix=SIZE

// RUN: echo '{"cluster": {"world_size": 1, "node_ids": ["a"]}, "nodes": {"a": {"cpu_arch": "x86_64", "gpus": [], "cost": -1}}}' > %t/negative.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/negative.json 2>&1 | FileCheck %s --check-prefix=COST

// A cost that does not fit the f32 it is stored as would become inf.
// RUN: echo '{"cluster": {"world_size": 1, "node_ids": ["a"]}, "nodes": {"a": {"cpu_arch": "x86_64", "gpus": [], "cost": 1e300}}}' > %t/huge_cost.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/huge_cost.json 2>&1 | FileCheck %s --check-prefix=COST

// RUN: echo '{"cluster": {"world_size": 1, "node_ids": ["a"],}, "nodes": {}}' > %t/invalid.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/invalid.json 2>&1 | FileCheck %s --check-prefix=INVALID

// RUN: echo '{"cluster": {"world_size": 1, "node_ids": ["a"]}, "nodes": {"a": {"cpu_arch": "x86_64", "gpus": {}}}}' > %t/gpus.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/gpus.json 2>&1 | FileCheck %s --check-prefix=GPUS

// RUN: echo '{"cluster": {"world_size": 1, "node_ids": ["a"]}, "nodes": {"a": {"cpu_arch": "x86_64", "gpus": [{"id": 1.5, "arch": "sm_80"}]}}}' > %t/gpu_float_id.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/gpu_float_id.json 2>&1 | FileCheck %s --check-prefix=GPU

// RUN: echo '{"cluster": {"world_size": 1, "node_ids": ["a"]}, "nodes": {"a": {"cpu_arch": "x86_64", "gpus": [{"id": 4294967296, "arch": "sm_80"}]}}}' > %t/gpu_big_id.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/gpu_big_id.json 2>&1 | FileCheck %s --check-prefix=GPU

// RUN: echo '{"cluster": {"world_size": 1, "node_ids": ["a"]}, "nodes": {"a": {"cpu_arch": "x86_64", "gpus": [{"id": 0, "arch": ""}]}}}' > %t/gpu_arch.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/gpu_arch.json 2>&1 | FileCheck %s --check-prefix=GPU

// RUN: echo '{"cluster": {"world_size": 1, "node_ids": ["a"]}, "nodes": {"a": {"cpu_arch": "x86_64", "gpus": [{"id": 0, "arch": "sm_80"}, {"id": 0, "arch": "sm_80"}]}}}' > %t/gpu_twice.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/gpu_twice.json 2>&1 | FileCheck %s --check-prefix=GPU_TWICE

// A misspelt key would otherwise be ignored, and the cost default to 1.
// RUN: echo '{"cluster": {"world_size": 1, "node_ids": ["a"]}, "nodes": {"a": {"cpu_arch": "x86_64", "gpus": [], "Cost": 4}}}' > %t/node_key.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/node_key.json 2>&1 | FileCheck %s --check-prefix=NODE_KEY
// RUN: echo '{"cluster": {"world_size": 1, "node_ids": ["a"]}, "nodes": {"a": {"cpu_arch": "x86_64", "gpus": [{"id": 0, "arch": "sm_80", "memory": 8}]}}}' > %t/gpu_key.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/gpu_key.json 2>&1 | FileCheck %s --check-prefix=GPU_KEY
// RUN: echo '{"cluster": {"world_size": 1, "node_ids": ["a"], "size": 1}, "nodes": {"a": {"cpu_arch": "x86_64", "gpus": []}}}' > %t/cluster_key.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/cluster_key.json 2>&1 | FileCheck %s --check-prefix=CLUSTER_KEY

// RUN: echo '{"cluster": {"world_size": 1, "node_ids": ["a"]}, "nodes": {"a": {"cpu_arch": "x86_64", "gpus": []}, "b": {"cpu_arch": "x86_64", "gpus": []}}}' > %t/unlisted.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/unlisted.json 2>&1 | FileCheck %s --check-prefix=UNLISTED

// A valid config with GPUs, and one with a GPU-less node, are attached in
// cluster.node_ids order.
// RUN: echo '{"cluster": {"world_size": 2, "node_ids": ["g", "c"]}, "nodes": {"c": {"cpu_arch": "aarch64", "gpus": []}, "g": {"cpu_arch": "x86_64", "cost": 2.5, "gpus": [{"id": 0, "arch": "sm_61", "model": "GTX"}, {"id": 1, "arch": "sm_80"}]}}}' > %t/gpus_ok.json
// RUN: %dhir_opt %s --dhir-attach-topology=config=%t/gpus_ok.json | FileCheck %s --check-prefix=VALID

// The checked-in configs are valid.
// RUN: %dhir_opt %s --dhir-attach-topology=config=%S/../../configs/system_config.json -o /dev/null
// RUN: %dhir_opt %s --dhir-attach-topology=config=%S/../../configs/system_configold.json -o /dev/null
// RUN: %dhir_opt %s --dhir-attach-topology=config=%S/../../configs/system_config_1_cpu.json -o /dev/null
// RUN: %dhir_opt %s --dhir-attach-topology=config=%S/../../configs/system_config_2_cpu.json -o /dev/null
// RUN: %dhir_opt %s --dhir-attach-topology=config=%S/../../configs/system_config_3_cpu.json -o /dev/null
// RUN: %dhir_opt %s --dhir-attach-topology=config=%S/../../configs/system_config_4_cpu.json -o /dev/null
// RUN: %dhir_opt %s --dhir-attach-topology=config=%S/../../configs/system_config_6_cpu.json -o /dev/null
// RUN: %dhir_opt %s --dhir-attach-topology=config=%S/../../configs/system_config_4_cpu_with_costs.json -o /dev/null
// RUN: %dhir_opt %s --dhir-attach-topology=config=%S/../../configs/system_config_8_cpu.json -o /dev/null
// RUN: %dhir_opt %s --dhir-attach-topology=config=%S/../../configs/system_config_16_cpu.json -o /dev/null
// RUN: %dhir_opt %s --dhir-attach-topology=config=%S/../../configs/system_config_32_cpu.json -o /dev/null
// RUN: %dhir_opt %s --dhir-attach-topology=config=%S/../../configs/system_config_64_cpu.json -o /dev/null
// RUN: %dhir_opt %s --dhir-attach-topology=config=%S/../../configs/system_config_2_mixed.json -o /dev/null
// RUN: %dhir_opt %s --dhir-attach-topology=config=%S/../../configs/system_config_1_gpu.json -o /dev/null
// RUN: %dhir_opt %s --dhir-attach-topology=config=%S/../../configs/system_config_2_gpu.json -o /dev/null
// RUN: %dhir_opt %s --dhir-attach-topology=config=%S/../../configs/system_config_3_hetero.json -o /dev/null

// OPEN: error: could not open system config '{{.*}}': {{.+}}
// NO_CLUSTER: error: system config '{{.*}}array.json': 'cluster' must be an object
// NO_NODES: error: system config '{{.*}}': 'nodes' must be an object
// WORLD_SIZE: error: system config '{{.*}}': 'cluster.world_size' must be an integer
// NODE_IDS: error: system config '{{.*}}': 'cluster.node_ids' must be a non-empty array of node names
// UNKNOWN: error: system config '{{.*}}': node 'a' is in 'cluster.node_ids' but not in 'nodes'
// CPU_ARCH: error: system config '{{.*}}': node 'a': 'cpu_arch' must be a non-empty string
// TWICE: error: system config '{{.*}}': node 'a' is in 'cluster.node_ids' twice
// SIZE: error: system config '{{.*}}': 'cluster.world_size' must equal the number of 'cluster.node_ids' (1): it counts nodes, not MPI ranks or GPUs
// COST: error: system config '{{.*}}': node 'a': 'cost' must be a positive number that fits a 32-bit float
// GPU: error: system config '{{.*}}': node 'a': each of 'gpus' needs a non-negative integer 'id', a non-empty string 'arch' and, if given, a string 'model'
// INVALID: error: system config '{{.*}}invalid.json' is not valid JSON: parse error at line 1, column {{[0-9]+}}:
// GPUS: error: system config '{{.*}}': node 'a': 'gpus' must be an array
// GPU_TWICE: error: system config '{{.*}}': node 'a': GPU id 0 appears twice
// NODE_KEY: error: system config '{{.*}}': node 'a': unknown key 'Cost'
// GPU_KEY: error: system config '{{.*}}': node 'a': unknown key 'memory' in 'gpus'
// CLUSTER_KEY: error: system config '{{.*}}': unknown key 'size' in 'cluster'
// UNLISTED: error: system config '{{.*}}': node 'b': not in 'cluster.node_ids', so it would be ignored

// VALID: dhir.target_devices = [#dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 2.500000e+00 : f32, "node_id" = "g:gpu0", "gpu_count" = 2 : i32, "gpu_arch" = ["sm_61", "sm_80"], "gpu_id" = [0 : i32, 1 : i32]>, #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 2.500000e+00 : f32, "node_id" = "g:gpu1", "gpu_count" = 2 : i32, "gpu_arch" = ["sm_61", "sm_80"], "gpu_id" = [0 : i32, 1 : i32]>, #dlti.target_device_spec<"type" = "node", "arch" = "aarch64", "cost" = 1.000000e+00 : f32, "node_id" = "c", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>]

func.func @f() {
  return
}
