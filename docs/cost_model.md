# Device cost model (issue #9)

DHIR splits work across the nodes of a cluster in proportion to `1 / cost`
(`libs/utils.cc`, `includes/system_config.h`). So a node's `cost` is its
**relative time per unit of work**: the fastest node has cost 1.0, and a node
that takes 3× as long has cost 3.0. Until now the costs were typed into the
cluster config by hand. `tools/costgen/dhir_costgen.py` computes them.

## Method

1. **Measure each node** with two short single-threaded benchmarks
   (`tools/costgen/microbench.c`):
   - `triad`: memory bandwidth B (GB/s), `a[i] = b[i] + s*c[i]` on 256 MB arrays.
   - `fma`: arithmetic rate F (GFLOP/s), 16 independent multiply-add chains held in
     registers.

   Each test runs 5 times and the median is kept, because single runs on a shared
   machine are noisy.
2. **Model the time per unit of work** with a roofline. For a kernel with
   arithmetic intensity I (FLOP per byte moved):

   ```
   t = max(1 / F, 1 / (I * B))
   cost = t / min over nodes of t
   ```

   | `--workload` | I (FLOP/byte) | Reasoning |
   |---|---|---|
   | `stencil` | 0.4 | 1-D Jacobi: 3 flops per element, ~8 bytes of f32 traffic. Memory-bound. |
   | `gemm` | 50 | Matrix multiply reuses data heavily. Compute-bound. |

   `--intensity` overrides these values.
3. **Optionally, calibrate with the real kernel.** Build the DHIR program for a single
   node, run it on every node (`measure --kernel`), and use the measured times directly:
   `cost = time / fastest time`. When every node has a timing for the chosen
   `--workload`, `assign` uses it instead of the roofline. This captures effects that
   two benchmarks cannot (see GEMM below).

## Why measure instead of using spec sheets

On an Apple M4, the efficiency cores run at roughly 1.5× lower clock than the
performance cores. Measured on one core of each:

| Test | Performance core | Efficiency core | Slowdown |
|---|---|---|---|
| triad, 256 MB | 86.4 GB/s | 19.9 GB/s | 4.3× |
| fma | 33.0 GFLOP/s | 7.6 GFLOP/s | 4.3× |
| Jacobi through DHIR (n = 2M, 300 steps) | 0.48 s | 1.77 s | 3.7× |

The cores also differ in width and cache, so a clock-based estimate (1.5×) is far
off the measured 4×. Short benchmarks capture this directly.

## Usage

```bash
# On each node (or, to emulate a slower node on an Apple Silicon Mac,
# add --prefix "taskpolicy -b" to run on the efficiency cores):
tools/costgen/dhir_costgen.py measure --out node2.profile.json

# Fill in the costs:
tools/costgen/dhir_costgen.py assign --config system_config.json \
    --profiles node0=node0.profile.json node1=node1.profile.json node2=node2.profile.json \
    --workload stencil --out system_config_costed.json
```

To calibrate with the real kernel, build the program for one node (a cluster config
with a single node) and time it on each node. `--time-regex` reads the time the program
prints. Without it the tool uses wall-clock time, which also counts process and MPI
start-up (~0.4 s here) and pulls ratios toward 1.

```bash
tools/costgen/dhir_costgen.py measure --out node2.profile.json \
    --kernel-name gemm --kernel "./gemm_1node" --time-regex 'Slowest rank: ([0-9.]+)'
tools/costgen/dhir_costgen.py assign ... --workload gemm ...   # uses the kernel times
```

`tools/costgen/run_microbench.sh` prints the benchmark slowdowns between
performance and efficiency cores across several array sizes.

## Evaluation

Setup:
- Apple M4, Open MPI 5, 3 ranks on one machine.
- Rank 2 runs under `taskpolicy -b`, which keeps it on the efficiency cores: an
  emulated slow node.
- Jacobi 1-D (`tests/polybench/jacobi.mlir` with n = 2,000,000 and 300 steps),
  5 runs each.
- Every run was checked against a serial reference: exact match.

| Costs (node0, node1, node2) | Median | Range |
|---|---|---|
| 1, 1, 1 (default) | 1.005 s | 0.96–1.06 |
| 1, 1, 3 (hand-picked) | 0.801 s | 0.74–0.89 |
| 1, 1, 4 (hand-picked) | 0.772 s | 0.70–0.87 |
| **1, 1, 4.33 (this tool)** | **0.773 s** | 0.69–0.78 |

The computed costs match the best hand-picked choice and are 23% faster than
equal costs. Calibrating with the Jacobi kernel itself gives a cost of 4.28. In a later
same-session run: equal 1.053 s, roofline (4.33) 0.813 s, calibrated (4.28) 0.801 s.
These are the same within noise, so for this memory-bound kernel the two benchmarks
are enough.

### GEMM

`tests/polybench/gemm.mlir` at 1000×1000 (f32), same setup, 5 runs each, all in one
session, results exact. Running it needed a fix in `conversions/MPIToLLVM.cc`: the message
count for a 2-D memref used only dimension 0, so each rank sent 100 floats instead of
its 100×300 rows.

One rank alone: performance core 1.03 s, efficiency core 6.97 s, a **6.8×** slowdown
(Jacobi: 4.3×).

| Costs (node0, node1, node2) | Median | Range |
|---|---|---|
| 1, 1, 1 (default) | 2.315 s | 2.01–2.39 |
| 1, 1, 4.61 (roofline, `--workload gemm`) | 0.831 s | 0.77–0.86 |
| 1, 1, 6.5 (hand-picked) | 0.738 s | 0.69–0.77 |
| **1, 1, 6.78 (calibrated with the GEMM kernel)** | **0.704 s** | 0.65–0.72 |

The roofline cost is 2.8× faster than equal costs, and calibrating gains another 15%.
The calibrated cost is 3.3× faster than equal costs and the best of those tried.

**Why the roofline underestimates GEMM here.** It assumes GEMM is limited by multiply-add
throughput (4.6× slower on the efficiency core). DHIR's pipeline runs `llc` without
LLVM's optimization passes, so the generated loop loads, adds to and stores `C[i][j]`
in memory on every iteration instead of keeping the sum in a register. Timed per
iteration:

| Loop | Performance core | Efficiency core | Ratio |
|---|---|---|---|
| DHIR's generated GEMM | 1.0 ns | 8.0 ns | ~8× |
| Same pattern in C, sum in memory | 2.2 ns | 6.5–7.4 ns | ~3× |
| Same pattern in C, sum in a register | 0.54 ns | 2.0 ns | ~3.7× |

The performance core runs DHIR's exact instruction sequence twice as fast as a
near-identical C copy. Our guess is that it can skip the store-then-reload delay when
the load and store use the same address registers, and the efficiency core cannot. A
microbenchmark tuned to this would fit one chip, so the tool times the real kernel
instead.

## Limitations and next steps

- One `cost` per node, but the right value depends on the kernel: here 3.7× for
  Jacobi and 6.5× for GEMM on the same core. `--workload` picks one; a per-task cost would need
  DHIR changes. Related: issue #8.
- Network and communication cost are not modelled. In the experiment above, time
  stays above the all-fast-cores time partly because each step exchanges whole
  arrays (issue #6).
- Two benchmarks miss effects specific to the generated code (the GEMM gap above).
  Kernel calibration fixes this, but needs a single-node build of each workload and a
  run on each node.
- Running DHIR's LLVM IR through `opt -O2` before `llc` would likely speed up every
  kernel and change the ratios. Worth testing.
- `measure` runs on one node at a time. Measuring all nodes at once through MPI
  would be the natural next step on a real cluster.
- The slow node here is an emulation (efficiency core at background priority),
  which is noisier than a real heterogeneous cluster.
