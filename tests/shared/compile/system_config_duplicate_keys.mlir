// REQUIRES: tier0
// DHIR-CATEGORY: cli-dlti
// json::parse accepts a key given twice in one object and keeps the last
// value, so a node listed twice silently replaced the first (here an
// x86_64 node with cost 0.25 became an aarch64 node with a GPU). The config
// is rejected now, naming the key by its JSON pointer.
// RUN: rm -rf %t && mkdir -p %t
// RUN: echo '{"cluster": {"world_size": 1, "node_ids": ["n0"]}, "nodes": {"n0": {"cpu_arch": "x86_64", "gpus": [], "cost": 0.25}, "n0": {"cpu_arch": "aarch64", "gpus": [{"id": 0, "arch": "sm_61"}]}}}' > %t/node.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/node.json 2>&1 | FileCheck %s --check-prefix=NODE
// RUN: echo '{"cluster": {"world_size": 1, "node_ids": ["n0"]}, "nodes": {"n0": {"cpu_arch": "x86_64", "gpus": [{"id": 0, "arch": "sm_61"}, {"id": 1, "arch": "sm_61", "id": 2}]}}}' > %t/gpu.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/gpu.json 2>&1 | FileCheck %s --check-prefix=GPU
// RUN: echo '{"cluster": {"world_size": 1, "node_ids": ["a/b"]}, "nodes": {"a/b": {"cpu_arch": "x86_64", "gpus": []}}, "cluster": {}}' > %t/top.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/top.json 2>&1 | FileCheck %s --check-prefix=TOP
// RUN: echo '{"cluster": {"world_size": 1, "node_ids": ["a/b"]}, "nodes": {"a/b": {"cpu_arch": "x86_64", "gpus": [], "cpu_arch": "aarch64"}}}' > %t/escaped.json
// RUN: not %dhir_opt %s --dhir-attach-topology=config=%t/escaped.json 2>&1 | FileCheck %s --check-prefix=ESCAPED
// The same key in two objects is fine.
// RUN: echo '{"cluster": {"world_size": 2, "node_ids": ["a/b", "c"]}, "nodes": {"a/b": {"cpu_arch": "x86_64", "gpus": []}, "c": {"cpu_arch": "x86_64", "gpus": []}}}' > %t/ok.json
// RUN: %dhir_opt %s --dhir-attach-topology=config=%t/ok.json | FileCheck %s --check-prefix=OK

// NODE: error: system config '{{.*}}node.json' gives the key at /nodes/n0 twice
// GPU: error: system config '{{.*}}gpu.json' gives the key at /nodes/n0/gpus/1/id twice
// TOP: error: system config '{{.*}}top.json' gives the key at /cluster twice
// ESCAPED: error: system config '{{.*}}escaped.json' gives the key at /nodes/a~1b/cpu_arch twice
// OK: "node_id" = "a/b"
// OK: "node_id" = "c"
module {
}
