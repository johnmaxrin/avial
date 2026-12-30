# DHIR system configs

Pass a JSON topology as the second positional argument to `dhir-opt` or use
`--dhir-attach-topology=config=path/to/config.json`. A minimal CPU config is

```json
{
  "cluster": {"world_size": 1, "node_ids": ["n0"]},
  "nodes": {"n0": {"cpu_arch": "x86_64", "gpus": []}}
}
```

## Topology

- `cluster.node_ids` lists distinct, nonempty node names in logical order.
  The keys in `nodes` must match exactly. `cluster.world_size` is the number
  of **nodes** and must be at least one.
- Each node needs a nonempty `cpu_arch` string (match `uname -m`) and a
  `gpus` array. An empty array gives one CPU device. Otherwise each GPU
  gives one logical device. Run one MPI rank per logical device. For example,
  [one node with two GPUs](system_config_1_node_2_gpus.json) needs two ranks.
- Each GPU needs a nonempty `arch` string and an integer `id` between 0 and
  2³¹ − 1, unique within its node. The ID is recorded for reference. The
  optional `model` string is ignored. GPU compilation uses `arch` (e.g.
  `sm_75`) and requires a common architecture across GPUs.
- A node's optional `cost` is a positive normal 32-bit float, default 1.
  Work splitting weights each device by the inverse of its cost. See the
  [unequal CPU costs](system_config_4_cpu_with_costs.json) example.

[system_configold.json](system_configold.json) is a historical six-node
fixture with three CPU nodes and three single-GPU nodes. The
[parser tests](../shared/compile/system_config_errors.mlir) still check it.
Its `H100` labels do not override the configured `sm_61` target.

## Optional calibration

[Topology attachment](../../libs/clusterConfig.cc) replaces previous profile
attributes on the module. Nonempty top-level `machine` and `network` objects
supply `dhir.machine` and `dhir.network` respectively. Put node overrides directly in
`nodes.<id>`, with link data in `nodes.<id>.network`. If any node supplies
measurements, `dhir.node_profiles` has one dictionary per logical device in
`dhir.target_devices` order. A multi-GPU node repeats its profile for each
GPU. Devices without measurements get empty dictionaries.

The [OpenMP report](../../conversions/ompCostModelPass.cc) starts with
`dhir.machine`, overlays only the supplied fields from
`dhir.node_profiles[0]` (including zero), then applies nonzero thread and
cache overrides from the command line. Missing thread and cache sizes use
host detection. Profiles for other devices are retained. These measurements
do not affect placement, work splitting or runtime rank matching.

| Machine key | Node key | Unit or purpose |
| --- | --- | --- |
| `R_strided` | `compute_rate_strided` | DRAM strided FLOP/s |
| `R_llc` | `compute_rate_llc` | Last-level cache strided FLOP/s |
| `R_l1` | `compute_rate_l1` | L1 strided FLOP/s |
| `R_contiguous` | `compute_rate_contiguous` | Contiguous FLOP/s |
| `memory_bandwidth` | `memory_bandwidth` | Bytes/s |
| `overhead` | `overhead` | Startup seconds |
| `h_first_parallel_entry` | `omp_first_entry_latency` | First parallel entry in seconds |
| `h_parallel_entry` | `omp_entry_latency` | Each subsequent entry in seconds |
| `threads` | `threads` | OpenMP team size for estimates |
| `l1_bytes`, `llc_bytes` | Same | Cache capacities in bytes |

Append `_serial` to any of the first four keys on either side for a
single-thread rate. A missing or zero serial rate falls back to the team
rate. A valid report needs all four team rates and `memory_bandwidth`
strictly positive to predict seconds. Otherwise it prints
`predicted_seconds=uncalibrated`. The boolean `calibrated` flag at the top
level, on a machine or on a node does not enable prediction.

The parser also accepts these aliases. Values for two spellings of the same
field must agree within one profile.

- Machine keys `R_flop_per_second`, `R_contiguous_flop_per_second`,
  `R_scalar` or `R_scalar_flop_per_second`, and `R_dram_serial` map to
  `R_strided`, `R_contiguous`, `R_l1`, and `R_strided_serial` respectively.
  `B_byte_per_second` and `c_seconds` map to `memory_bandwidth` and `overhead`.
  Both machine entry keys also accept a trailing `_seconds`.
- Node keys `compute_rate_scalar` and `compute_rate_dram_serial` map to
  `compute_rate_l1` and `compute_rate_strided_serial` respectively.

The report loads `memory_bytes` but does not use it in its estimate.
Both scopes also accept `strided_flop_threshold` (0 to 1), `R_l1_ratio`,
`R_llc_ratio` and `R_contiguous_ratio` (also with lowercase `r`). These
fields and the node-only `bandwidth` are metadata. Use `memory_bandwidth`
for the report.

Both network objects accept `alpha_seconds`, `beta_seconds_per_byte`,
`barrier_seconds`, `bandwidth_byte_per_second` and boolean `is_root`.
A null bandwidth is omitted. The compiler preserves these measurements
without using them for cost estimates or communication decisions.

Counts and capacities must be positive signed 64-bit integers, with
`threads` limited to 2³¹ − 1. Other numeric measurements must be finite and
nonnegative. Duplicate JSON keys and unknown fields inside cluster, node,
GPU, machine or network objects are errors.

See the [compute](../../calibration/compute/README.md) and
[network](../../calibration/network/README.md) calibration scripts for
generating configs. The detailed diagnostic profiles have their own schemas.
