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
