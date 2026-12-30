# Compute Calibration

The OpenMP cost report uses measured CPU throughput, memory bandwidth and
runtime overheads to estimate execution time. See the
[system config reference](../../tests/configs/README.md#optional-calibration)
for field names and how the report selects a profile.

## What It Measures
- **Compute Rates ($R$)**: FLOP/s across memory regimes (`l1`, `llc`, `dram`, and `contiguous`).
- **Single-Thread Rates**: Serial execution throughputs for single-threaded loops.
- **Memory Bandwidth ($B$)**: Effective bytes/second streaming bandwidth.
- **Runtime Overheads**: Execution startup floor ($c$) and OpenMP parallel invocation latency ($h$).
- **Cache Capacities**: Detected or overridden L1, LLC, and DRAM sizes.

---

## 1. Single-Node Calibration (`calibrate.py`)

The benchmark runs on one rank. Use a single-CPU-node config for measurement.
`--update-config` edits an existing file in place, setting the `machine`
defaults and copying the same measurements to every node in that file.

### Usage
```bash
workdir=$(mktemp -d)
cp tests/configs/system_config_1_cpu.json "$workdir/system_config.calibrated.json"
python3 calibration/compute/calibrate.py \
  --config tests/configs/system_config_1_cpu.json \
  --workdir "$workdir" --update-config "$workdir/system_config.calibrated.json"
build/bin/dhir-opt --dhir-omp-cost-model-report tests/bench/polybench/gemm.mlir \
  "$workdir/system_config.calibrated.json"
```

### Key Options
- `--config <file>` supplies the measurement topology.
- `--update-config <file>` selects the file to edit.
- `--workdir <dir>` places builds and default profile and CSV outputs in this directory.
- `--num-threads <int>`: OpenMP thread count to benchmark (defaults to all available cores).
- `--profile <file>`: Detailed JSON diagnostic fit report (default: `calibration/compute/profiles/machine_profile.json`).
- `--raw-csv <file>`: CSV timing records output (default: `calibration/compute/profiles/calibration_raw.csv`).
- `--auto-size`: Dynamically size anchor kernels to target runtime and cache tiers (default: enabled).
- `--only-calibrate`: Profile hardware and write outputs without running validation checks.
- `--validate`: Run validation gates against polybench anchor kernels after fitting.

---

## 2. Cluster Calibration (`run_parallel_calibrate.py`)

Coordinates concurrent per-node calibration across an MPI cluster and aggregates results into a single configuration.

### How It Works
- Runs `calibrate.py` concurrently on each cluster node via `mpirun`.
- Nodes synchronize rank status and intermediate outputs using a shared filesystem directory (`--workdir`).
- Each node measures its local hardware independently.
- Rank 0 aggregates all per-node fits and updates the respective `nodes.<node_id>` blocks.

### Cluster Usage
```bash
python3 calibration/compute/run_parallel_calibrate.py \
  --config tests/configs/system_config.json \
  --output-config system_config.calibrated.json \
  --workdir /mnt/shared_nfs/calib_work \
  --mpi-flags "--hostfile hostfile --bind-to none"
```

### Key Options
- `--config <file>`: Input cluster configuration containing `cluster.node_ids` (default: `tests/configs/system_config.json`).
- `--output-config <file>`: Output configuration file (default: `<config>.calibrated.json`).
- `--in-place`: Overwrite `--config` directly instead of writing to a new file.
- `--workdir <dir>`: Shared directory (e.g. NFS mount) visible to all nodes.
- `--mpi-flags <str>`: Flags forwarded to `mpirun` (e.g. `--hostfile`, `--bind-to none`, environment exports).
- `--nodes <list>`: Specific subset of node IDs to calibrate (default: all nodes).

---

## Outputs

Both scripts write node rates as `compute_rate_strided` (DRAM),
`compute_rate_llc`, `compute_rate_l1` and `compute_rate_contiguous`, with
`_serial` versions for a single thread. The cluster script updates the
measured nodes individually and leaves `machine` unchanged. The compiler
uses only the first logical device's overrides in the OpenMP report.

`machine_profile.json` contains the detailed fit and optional validation
results. The cluster script and `--only-validate` read `representative_machine`
from this file. The `raw_csv` field records only the timing file's name.
Use `--raw-csv` to choose where to write it.
