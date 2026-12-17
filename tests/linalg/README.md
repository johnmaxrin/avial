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
| 4 | `models/`, `models/matrix/` | Many kinds of model at moderate size, each for the ML lowering paths it adds, and a batch-by-rank matrix. What the compiler cannot do yet is kept as `XFAIL` ("Known limits" below). `.github/workflows/linalg-heavy-tests.yml` runs it, apart from tiers 0-3. |
| 5 | `models/` | Real-size models and real-GPU runs. Started by hand only (that workflow's `workflow_dispatch`). No tests yet. |

Tiers are lit features (`// REQUIRES: tierN`), so a test's directory is about where it came from, not its tier.
Tests of tiers 4 and 5 are left out of a run that does not select their tier, not reported as unsupported; so are
tests of tiers 0-3 when only tier 4 or 5 is selected. lit leaves tests out by file name, so a file name must not be
used in two tiers (lit stops with an error if it is).

## Running

```sh
cmake -G Ninja -B build -DMLIR_DIR=... -DLLVM_DIR=... && ninja -C build dhir-opt dhir_runtime dhir_profile dhir_gpu dhir_mock_gpu
python3 -m venv .venv-linalg-tests && .venv-linalg-tests/bin/pip install -r tests/linalg/requirements.txt
lit -sv tests -Dtiers=0,1,2,3      # what CI runs
```

Tiers 2 and 3 need torch, torchvision and torch-mlir from `requirements.txt`; tiers 0 and 1 only need `lit`.

The heavier tiers are selected on their own, and need `requirements-heavy.txt`:

```sh
.venv-linalg-tests/bin/pip install -r tests/linalg/requirements-heavy.txt
lit -sv tests -Dtiers=4 -j2 --timeout=900 --time-tests    # what linalg-heavy-tests.yml runs
lit -sv tests -Dtiers=5 --filter NAME                     # by hand
```

`-j2` because every test runs 4 ranks (up to 8 in `models/matrix/`) of `OMP_NUM_THREADS` threads each. A tier-4 test
may take 6 minutes and 4 GB on 4 CPUs; anything bigger belongs to tier 5.

The tests need `FileCheck`; the runtime tests also need `mpirun`, `mpicc`/`mpicxx`, clang, hwloc,
`mlir-translate` and `libmlir_c_runner_utils`. Open MPI and MPICH (or an MPICH-ABI derivative) both work: lit
detects which one `mpirun` belongs to (`tools/mpi_impl.sh`) and lowers for it. Build `dhir_runtime` against the
same MPI. CI runs the suite once with each.

Useful environment variables (see `tests/lit.cfg.py` and `tests/tools/env.sh` for all of them):
- `DHIR_BUILD_DIR`: build tree holding `bin/dhir-opt` and `libdhir_runtime.a` (default `build/`).
- `DHIR_TEST_OUTPUT`: lit output dir (default `build/lit_output`). Each run's work dir goes under `work/`, and is kept on failure.
- `DHIR_KEEP_WORK=1`: keep every work dir (bufferized/lowered MLIR, `.ll`, binary).
- `DHIR_MODEL_CACHE`: export cache of tiers 3-5 (default `~/.cache/dhir-models`). It is regenerated when the scripts in
  `frontends/torch/` or the torch packages change.
- `DHIR_PYTHON`: Python for tiers 2-5 (default `.venv-linalg-tests` if present, else lit's Python).
- `DHIR_KERNEL_OPT`: compiler flags for the lowered kernel, e.g. `-O2` (default none: it is compiled without
  optimization, which keeps compile times low but makes the models run slowly).
- `DHIR_MPI_IMPL`: `openmpi` or `mpich`, to override the detection. Tests can require it as a lit feature.
- `DHIR_CUDA_PATH`: a CUDA toolkit (else the one `ptxas` on `PATH` belongs to). Enables the optional tests that
  need `ptxas`, `fatbinary` or libdevice; without it, GPU tests compile kernels to PTX only. lit asks `ptxas`
  which architectures it assembles: CUDA 9 to 12 have sm_61, CUDA 10 and newer sm_75 (CUDA 13 dropped sm_50 to
  sm_72), and lit prints what it found ("CUDA toolkit features: ...").
- `DHIR_GPU_ARCH`: the GPU architecture of the GPU tests. The GPU configs in `tests/configs` (`1_gpu`, `2_gpu`,
  `2_mixed`, `3_hetero`) are for the cluster's GPUs (sm_61, Pascal), and that is the default; with another one
  (e.g. `sm_75` for Colab's T4) lit copies them with that architecture and the tests use the copies.
  `system_config_1_t4.json` describes Colab's Tesla T4 and is never retargeted; `gpu_sm61.mlir` and `gpu_t4.mlir`
  compile for each of the two whatever `DHIR_GPU_ARCH` is.
- `DHIR_PIPELINE`: override the dhir-opt flags. Runtime tests pick their cluster config per test (`--config`,
  default by `DHIR_CONFIG_KIND`, below); `DHIR_CONFIG` only applies to `tools/lower_linalg_to_llvmir.sh`.
- `DHIR_CONFIG_KIND`: `cpu` (default), `hetero` or `gpu`: the cluster of every runtime test that names no config
  of its own, for its rank count: `configs/system_config_<np>_cpu.json`, the same with one GPU on node0 (rank 0
  sees a GPU, the others do not), or with one GPU on every node, of architecture `DHIR_GPU_ARCH`. Every workload
  (the handwritten kernels, the generated blocks, the models) then also runs on heterogeneous and GPU-only
  clusters. Tests whose expected output belongs to one cluster (exact MPI counts, node types, a CPU-side abort, the
  match against PyTorch in `conformance.test`) name their config and run on it whatever the kind.
- `DHIR_GPU_RUNTIME`: what the GPU kinds link: `mock` (default; see below) or `cuda`, MLIR's CUDA runtime wrappers
  (`DHIR_GPU_LDFLAGS`), on a machine with a GPU. With `cuda`, the drivers check every result:
  `DHIR_CONFIG_KIND=gpu DHIR_GPU_RUNTIME=cuda lit -sv tests -Dtiers=0,1,2,3` on a GPU node of the cluster runs
  the whole suite on its GPU.

GPU programs are tested without a GPU under a mock of MLIR's CUDA runtime wrappers (`tests/tools/mock_gpu`,
`build_and_run_mpi.sh --mock-gpu`): device memory is inaccessible to the host, every GPU call is logged, and kernels
do not run, so those tests check the log of GPU calls, never the results: a driver prints `MOCK-GPU-DONE` instead
of comparing, and a run fails if a rank touches device memory from the host or leaves it allocated. `--gpu` links the real runtime
(`DHIR_GPU_LDFLAGS`) instead. The models have run on a real GPU (Colab's T4, through `tools/colab`):
`GPU_PERFORMANCE.md` has their results and timings. The CI workflow `.github/workflows/gpu-mock-tests.yml` runs
the whole suite under the mock, with MPICH (Ubuntu 26.04's Open MPI crashes on MPMD launches), in six jobs: on `hetero` and on `gpu` clusters, each with three CUDA toolkits:
the cluster's (sm_61, CUDA 9.0), sm_61 with CUDA 12.9, and Colab's (sm_75, CUDA 13.0). The toolkits' `ptxas`,
`fatbinary` and libdevice come from NVIDIA's package repositories (`tests/tools/fetch_cuda_toolkit.sh VERSION DIR`,
pinned by SHA-256, nothing installed), and no test may be unsupported. The `gpu` jobs also run the Colab kit's
checks under the mock (`tools/colab/run_gpu_checks.sh --mock`).

For timings and per-rank MPI tables (not part of the suite), see "Benchmarking" in `frontends/README.md`
(`frontends/common/bench.py`; `bench_smoke.test` checks its output format).

## Regenerating

Nothing generated is committed. Models come from `frontends/torch/export.py` (see `frontends/README.md`), and
their C drivers are generated from the entry function's signature by `frontends/common/emit_driver.py`:
- Tier 2 `mlp`: exported into the test's `%t` dir on every run.
- Tiers 3-5: exported into `DHIR_MODEL_CACHE`, and skipped while the export there is current.
- `*_onnx` tests take the same models through ONNX (`frontends/onnx/`); they need the `onnx` lit
  feature, which `onnx` and `onnxscript` from `requirements.txt` provide.

## Known limits found by the model tests

What the compiler (or torch-mlir) cannot do yet with a model of tiers 4-5. Each has a test marked `XFAIL`, with the same
reason in its `KNOWN-LIMIT` line. Stages: export, dhir-bufferize, linalg-to-dhir, std-to-dhir, dhir-to-mpi,
lower-to-llvm, clang, run, compare (wrong numbers), mock GPU.

| Model | Frontend | Failing stage | Op / pattern | Diagnostic | Test |
|-------|----------|---------------|--------------|------------|------|
| `norm_zoo` | torch | compare | `linalg.generic` whose body reads a computed tensor with `tensor.extract` (GroupNorm's scale and shift) | nan (wrong numbers) | `models/norm_zoo.test` |
| `lraspp_mbv3` | torch | compare | the same (bilinear upsampling of a computed tensor) | max abs diff 1.3 (wrong numbers) | `models/lraspp_mbv3.test` |
| `deeplabv3_mbv3` | torch | compare | the same (bilinear upsampling of a computed tensor) | max abs diff 1.8 (wrong numbers) | `models/deeplabv3_mbv3.test` |

The wrong numbers have one cause. A buffer that an op reads only inside its body is not an operand of its task, so the
task graph has no edge from the tasks that write the buffer, and the reader may be scheduled before them: in
GroupNorm's lowered module it is. It happens with one rank too. Lowered with upstream MLIR's passes, the same exports
agree with PyTorch. The smallest reproducer is a 1 x 1 convolution followed by
`nn.functional.interpolate(x, scale_factor=2)`; interpolating the model's input instead is right.

## Tier-4 timings

One run each on an Intel Core i3-1115G4 (2 cores, 4 threads, 7.5 GB; a laptop), Open MPI 5.0.11, LLVM 23.1.5, 4 ranks with
`OMP_NUM_THREADS=2`, kernels compiled without optimization (the default). Compile is everything from the exported MLIR to
the program; run is `mpirun`, including reading the inputs and comparing the outputs. Peak RSS is the largest process of
export, compile and run.

| Model | Source | Params | MLIR MB | Export s | Compile s | Run s (np 4) | Max abs diff | Peak RSS |
|-------|--------|--------|---------|----------|-----------|--------------|--------------|----------|
| `resnet18_224` | torchvision | 11.69 M | 94 | 7.8 | 58 | 41.5 | 3.6e-06 | 2.4 GB |
| `mobilenet_v2` | torchvision | 3.50 M | 29 | 8.2 | 56 | 14.1 | 3.2e-06 | 1.5 GB |
| `mobilenet_v3_small` | torchvision | 2.54 M | 21 | 6.8 | 48 | 3.5 | 8.9e-08 | 1.5 GB |
| `efficientnet_b0` | torchvision | 5.29 M | 43 | 9.6 | 91 | 16.7 | 8.3e-07 | 2.2 GB |
| `regnet_x_400mf` | torchvision | 5.50 M | 45 | 9.9 | 99 | 14.3 | 2.3e-05 | 2.6 GB |
| `lraspp_mbv3` | torchvision | 3.22 M | 26 | 7.5 | 86 | 5.3 | 1.3e+00 (XFAIL) | 2.6 GB |
| `deeplabv3_mbv3` | torchvision | 11.02 M | 89 | 11.2 | 136 | 23.9 | 1.8e+00 (XFAIL) | 3.1 GB |
| `convnext_small_cfg` | torchvision | 0.93 M | 8 | 4.1 | 17 | 1.5 | 6.6e-07 | 0.5 GB |
| `vit_tiny` | torchvision | 2.74 M | 22 | 4.8 | 51 | 6.0 | 1.1e-06 | 1.3 GB |
| `norm_zoo` | torch.nn | 0.02 M | 0.2 | 3.4 | 2 | 1.5 | nan (XFAIL) | 0.5 GB |
| `convt_decoder` | by hand | 0.06 M | 1 | 2.9 | 1 | 3.6 | 1.8e-07 | 0.5 GB |
| `mlp_wide` | torch.nn | 8.39 M | 67 | 3.5 | 25 | 7.3 | 2.0e-06 | 1.4 GB |

The whole tier takes 19 minutes there with `-j2` and an empty export cache: 19 minutes of test time for the models and
14 for `models/matrix/`, two tests at a time. Nearly all of it is compile time, and most of that is `mlir-translate`,
whose time grows faster than the number of ranks: for `vit_tiny` 40 s of 50 s at 4 ranks, 149 s of 176 s at 8.
