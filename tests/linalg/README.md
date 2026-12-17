# linalg → DHIR test suite

Runtime tests bufferize with `dhir-opt --dhir-bufferize` (which also frees every buffer it allocates), then run
`dhir-opt $DHIR_PIPELINE` (default `--mpi-impl=<detected> --linalg-to-dhir --std-to-dhir --dhir-to-mpi
--lower-to-llvm`; the generated code does not call `MPI_Init`), link the result with a C driver that owns
`MPI_Init`/`MPI_Finalize`, and run it
under `mpirun -np 4`. Compile-only tests run just the dhir-opt passes they check.

| Tier | Where | What it covers |
|------|-------|----------------|
| 0 | `compile/` | FileCheck on dhir-opt output: partitioning, broadcast flags, depgraph and MPI lowering, plus negative checks; and on the C drivers `frontends/common/emit_driver.py` generates, which `emit_driver_compiles.test` also compiles with `mpicc`. No MPI run. |
| 1 | `handwritten/` | One lowering feature per kernel (odd sizes, idle ranks, cost weights, broadcast, views, padding, …), checked numerically against a C reference. |
| 2 | `generated/blocks/`, `handwritten/matmul_relu` | Small composed blocks. `mlp` is exported from PyTorch into the lit output dir on every run; `conformance.test` runs it again through `frontends/common/conformance.py`, at 8 ranks. |
| 3 | `models/` | Whole models: PyTorch → torch-mlir → DHIR → executable (ResNet-18, batch 5; a transformer block, batch 2 x 16 tokens). |

Tiers are lit features (`// REQUIRES: tierN`), so a test's directory is about where it came from, not its tier.

## Running

```sh
cmake -G Ninja -B build -DMLIR_DIR=... -DLLVM_DIR=... && ninja -C build dhir-opt dhir_runtime dhir_profile dhir_gpu dhir_mock_gpu
python3 -m venv .venv-linalg-tests && .venv-linalg-tests/bin/pip install -r tests/linalg/requirements.txt
lit -sv tests -Dtiers=0,1,2,3      # what CI runs
```

Tiers 2 and 3 need torch, torchvision and torch-mlir from `requirements.txt`; tiers 0 and 1 only need `lit`.

The tests need `FileCheck`; the runtime tests also need `mpirun`, `mpicc`/`mpicxx`, clang, hwloc,
`mlir-translate` and `libmlir_c_runner_utils`. Open MPI and MPICH (or an MPICH-ABI derivative) both work: lit
detects which one `mpirun` belongs to (`tools/mpi_impl.sh`) and lowers for it. Build `dhir_runtime` against the
same MPI. CI runs the suite once with each.

Useful environment variables (see `tests/lit.cfg.py` and `tests/tools/env.sh` for all of them):
- `DHIR_BUILD_DIR`: build tree holding `bin/dhir-opt` and `libdhir_runtime.a` (default `build/`).
- `DHIR_TEST_OUTPUT`: lit output dir (default `build/lit_output`). Each run's work dir goes under `work/`, and is kept on failure.
- `DHIR_KEEP_WORK=1`: keep every work dir (bufferized/lowered MLIR, `.ll`, binary).
- `DHIR_MODEL_CACHE`: tier-3 export cache (default `~/.cache/dhir-models`). It is regenerated when the scripts in
  `frontends/torch/` or the torch packages change.
- `DHIR_PYTHON`: Python for tiers 2-3 (default `.venv-linalg-tests` if present, else lit's Python).
- `DHIR_MPI_IMPL`: `openmpi` or `mpich`, to override the detection. Tests can require it as a lit feature.
- `DHIR_CUDA_PATH`: a CUDA toolkit (else the one `ptxas` on `PATH` belongs to). Enables the optional tests that
  need `ptxas` or libdevice; without it, GPU tests compile kernels to PTX only.

GPU programs are tested without a GPU under a mock of MLIR's CUDA runtime wrappers (`tests/tools/mock_gpu`,
`build_and_run_mpi.sh --mock-gpu`): device memory is inaccessible to the host, every GPU call is logged, and kernels
do not run, so those tests check the log of GPU calls, never the results. `--gpu` links the real runtime
(`DHIR_GPU_LDFLAGS`) instead. The models have run on a real GPU (Colab's T4, through `tools/colab`):
`GPU_PERFORMANCE.md` has their results and timings.
- `DHIR_PIPELINE`: override the dhir-opt flags. Runtime tests pick their cluster config per test (`--config`,
  default `configs/system_config_<np>_cpu.json`); `DHIR_CONFIG` only applies to `tools/lower_linalg_to_llvmir.sh`.

For timings and per-rank MPI tables (not part of the suite), see "Benchmarking" in `frontends/README.md`
(`frontends/common/bench.py`; `bench_smoke.test` checks its output format).

## Regenerating

Nothing generated is committed. Models come from `frontends/torch/export.py` (see `frontends/README.md`), and
their C drivers are generated from the entry function's signature by `frontends/common/emit_driver.py`:
- Tier 2 `mlp`: exported into the test's `%t` dir on every run.
- Tier 3: exported into `DHIR_MODEL_CACHE`, and skipped while the export there is current.
- `*_onnx` tests take the same models through ONNX (`frontends/onnx/`); they need the `onnx` lit
  feature, which `onnx` and `onnxscript` from `requirements.txt` provide.
