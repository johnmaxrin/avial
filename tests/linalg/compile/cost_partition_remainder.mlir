// REQUIRES: tier0
// DHIR-CATEGORY: cost-partition-check
// The rows left over after each node's whole share go to the largest
// fractional shares (largest-remainder apportionment). Before, they went
// round-robin from node 0: over 2 rows with costs [100, 1] (shares 0.02 and
// 1.98), node 0, 100 times slower, got a row.
// RUN: rm -rf %t && mkdir -p %t
// RUN: echo '{"cluster": {"world_size": 2, "node_ids": ["slow", "fast"]}, "nodes": {"slow": {"cpu_arch": "x86_64", "gpus": [], "cost": 100}, "fast": {"cpu_arch": "x86_64", "gpus": []}}}' > %t/skewed.json
// RUN: %dhir_opt %s %t/skewed.json --linalg-to-dhir --distribute-min-work=0 | FileCheck %s --check-prefix=SKEWED
// Equal costs: equal fractions, so the earlier nodes get the extra rows (as
// before).
// RUN: echo '{"cluster": {"world_size": 3, "node_ids": ["a", "b", "c"]}, "nodes": {"a": {"cpu_arch": "x86_64", "gpus": []}, "b": {"cpu_arch": "x86_64", "gpus": []}, "c": {"cpu_arch": "x86_64", "gpus": []}}}' > %t/equal.json
// RUN: %dhir_opt %s %t/equal.json --linalg-to-dhir --distribute-min-work=0 | FileCheck %s --check-prefix=EQUAL

// SKEWED-LABEL: func.func @add
// SKEWED:       "dhir.task"
// SKEWED-SAME:    outRanges = array<i64: 0, 2>
// SKEWED-SAME:    "node_id" = "fast"
// SKEWED-NOT:   "dhir.task"

// EQUAL-LABEL: func.func @add
// EQUAL:       outRanges = array<i64: 0, 1>
// EQUAL-SAME:    "node_id" = "a"
// EQUAL:       outRanges = array<i64: 1, 2>
// EQUAL-SAME:    "node_id" = "b"
// EQUAL-NOT:   "dhir.task"
func.func @add(%a: memref<2x4xf32>, %b: memref<2x4xf32>, %o: memref<2x4xf32>) {
  linalg.add ins(%a, %b : memref<2x4xf32>, memref<2x4xf32>) outs(%o : memref<2x4xf32>)
  return
}
