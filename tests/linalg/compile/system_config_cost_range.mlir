// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// A node's cost is stored as an f32, so it must lie in [FLT_MIN, FLT_MAX].
// Before, only costs above FLT_MAX were rejected: 1e-46 became a cost of 0
// (which the device verifier rejects only once DHIR is loaded, so a module
// without DHIR ops passed attach-topology with it), and 1e-40 a denormal.
// RUN: rm -rf %t && mkdir -p %t
// RUN: echo '{"cluster": {"world_size": 1, "node_ids": ["a"]}, "nodes": {"a": {"cpu_arch": "x86_64", "gpus": [], "cost": 1e-46}}}' > %t/zero.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/zero.json 2>&1 | FileCheck %s --check-prefix=COST
// RUN: echo '{"cluster": {"world_size": 1, "node_ids": ["a"]}, "nodes": {"a": {"cpu_arch": "x86_64", "gpus": [], "cost": 1e-40}}}' > %t/denormal.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/denormal.json 2>&1 | FileCheck %s --check-prefix=COST
// RUN: echo '{"cluster": {"world_size": 1, "node_ids": ["a"]}, "nodes": {"a": {"cpu_arch": "x86_64", "gpus": [], "cost": 1.2e-38}}}' > %t/smallest.json
// RUN: %dhir_opt %s --dhir-attach-topology=config=%t/smallest.json | FileCheck %s --check-prefix=SMALLEST
// RUN: echo '{"cluster": {"world_size": 1, "node_ids": ["a"]}, "nodes": {"a": {"cpu_arch": "x86_64", "gpus": [], "cost": 3.4e38}}}' > %t/largest.json
// RUN: %dhir_opt %s --dhir-attach-topology=config=%t/largest.json | FileCheck %s --check-prefix=LARGEST

// COST: error: system config '{{.*}}': node 'a': 'cost' must be a positive number that fits a 32-bit float (from 1.17549435e-38 to 3.40282347e+38)
// SMALLEST: "cost" = 1.200000e-38 : f32
// LARGEST: "cost" = 3.400000e+38 : f32
module {
}
