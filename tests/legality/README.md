# DHIR Legality Tests

Unit tests (CTest) and end-to-end IR/native regression checks for DHIR's
analysis proofs, legality guards, and lowering transforms.

## Build and Run

```bash
cmake --build build --target dhir-opt dhir_runtime dhir-analysis-tests dhir-scatter-tests dhir-demand-tests dhir-workshare-tests -j$(nproc)
ctest --test-dir build --output-on-failure
python3 tests/legality/run.py --stages 1-8 --small-mvt --corpus
python3 tests/legality/run.py --stages 4 --tpacf-only
python3 tests/legality/run.py --stages 5 --measure-only
```

Common options for [run.py](run.py):

- `--list` — list stages and exit.
- `--stages SPEC` — run a subset (e.g. `--stages 8` or `--stages 1,3-5`).
- `--corpus` — also lower the 54 Polybench/Rodinia/Parboil kernels for selected stages 1–6 (LLVM lowerings are cached across stages).
- `--small-mvt` — run the stage 8 alias check with the 14×9 CI fixture in `tests/polybench/`. Without this flag, the same check uses the 2000×2000 benchmark input. Both cases test disjoint and overlapping outputs.
- `--skip-native` — skip MPI/OpenMP execution checks.
- `--dhir-opt PATH`, `--llvm-bin PATH`, `--baseline PATH` — override tool paths or compare against a baseline compiler.
- `--tpacf-only` (stage 4), `--measure-only` (stage 5), `--guards-only` (stage 6) — stage-specific modes.

Each run writes inputs, commands, IR, diagnostics, and `summary.json` under a
new `dhir-legality-tests-*` directory under `DHIR_TEST_OUTPUT` or the system
temporary directory. The traffic check compares resident and eager exchange
on the same stencil by removing halo and deferral metadata from the eager
task checkpoint. An explicit `--baseline` selects a separate compiler instead.

## Stages

| Stage | Coverage |
| --- | --- |
| 1 | Range proofs, affine band interchange, and equivalent-shard ownership |
| 2 | Dependence-driven fission and local histogram scheduling |
| 3 | Buffer demand and dataflow ownership plan |
| 4 | Exact integer reduction descriptors and descriptor verification |
| 5 | Shared slabs, forward validity, and multi-field stencil halos |
| 6 | Shared scalar access summaries and local worksharing |
| 7 | SCC loop distribution, SCF integer `select` min/max, and alias guards |
| 8 | `depGraph` `MayAlias` guards, spoofed/wide-int guard rejection, and `reinterpret_cast` fail-closed handling |

## Prerequisites

`BUILD_TESTING` must be enabled in CMake (default). Native checks require
a matching MPI launcher and `mpicxx`, LLVM tools (`mlir-translate`, `llc`, `clang`), `libomp`,
`hwloc`, and `libdhir_runtime.a` from the same build. Set `DHIR_BUILD_DIR` to select a build outside `build/`. The launcher determines the MPI ABI. Stages 4 and 5 also link
`libmlir_c_runner_utils` from the LLVM installation.

Useful compiler diagnostic flags: `--print-affine-band-decisions`,
`--print-ownership`, and `--print-local-workshare-decisions`.

## CPU backend workflow

[backend-tests.yml](../../.github/workflows/backend-tests.yml) runs on pull
requests with changes outside Markdown and on manual dispatch. Its Open MPI
and MPICH jobs build against LLVM 23 and run the four CTest proofs, stages
1–8, traffic and TPACF checks, default translations and plan checks, bounded
GEMM, Pathfinder and MRI-Q comparisons, and the OpenMP cost and calibration
tests. Download `cpu-backend-openmpi` or `cpu-backend-mpich` within seven
days for the logs, IR and tables.

To reproduce the default plan checks, run both commands from the repository
root with the same build and MPI implementation. Keep the full corpus and
the default rank counts of 1, 2 and 4 for the second command.

```sh
python3 tests/bench/check_lowering.py --output build/translation
python3 tests/bench/check_cpu_plans.py build/translation
```

[`check_lowering.py`](../bench/check_lowering.py) writes `translation.csv`
with the source hash, MPI implementation and translation status.
[`check_cpu_plans.py`](../bench/check_cpu_plans.py) compares selection,
task formation, MPI/OpenMP IR and LLVM IR. A broken invariant fails the
job. Optimization counts and fallback warnings are informational.

### Reading `cpu-plans.csv`

Each successful plan has one row in `translation/cpu-plans.csv`. Counts
describe static IR sites or compiler log entries. A site in a loop or
guard can execute many times or never.

| Columns | What to look for |
|---|---|
| `suite`, `kernel`, `ranks` | Benchmark suite, source filename stem and configured rank count. |
| `replicates`, `outputs` | Selected `dhir.replicate` regions and destinations in IR order. Spaces separate regions, commas separate outputs, and `local` denotes a non-argument value. The job summary counts a plan with zero regions as ordered. |
| `node_zero`, `axis_partitions` | Regions placed on logical node zero alone and regions with explicit partition axes. |
| `tasks`, `parallel_tasks` | Lowered tasks and the subset containing `scf.parallel`. |
| `guards` | `dhir.if_disjoint` and `dhir.all_disjoint` operations at the task stage. A single vote can cover several argument pairs. |
| `private_histograms`, `stencil_tasks` | Private histogram allocations and occurrences of `stencilPartitionDim` on tasks. |
| `sends`, `gathers`, `broadcasts` | `mpi.send` sites and calls to `dhir_comm_gather` and `dhir_comm_bcast` before LLVM lowering. Allgathers are excluded. |
| `workshares`, `scc_splits` | Accepted local worksharing rewrites and separations of acyclic work from a cyclic loop. |
| `fissions`, `interchanges` | Output-owned loop nests split into groups and affine bands permuted. |
| `retained`, `deferred` | Transfer trace entries keeping data local or deferring delivery until loop exit. |
| `resident`, `fallback_warnings` | Checked loop residency records and distribution fallback warnings in `mid.log`. |

For a surprising row, open `<suite>_<kernel>_<ranks>/mid.log` beside the CSV
and compare `selected.mlir`, `task.mlir` and `mid.mlir`. The [checkpoint
markers](../../README.md#resuming-saved-dhir-tasks) identify generated host
regions and guarded local rewrites.
