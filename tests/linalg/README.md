# linalg → DHIR test suite

Runtime tests bufferize with `dhir-opt --dhir-bufferize` (which also frees every buffer it allocates), then run
`dhir-opt $DHIR_PIPELINE` (default `--mpi-impl=<detected> --linalg-to-dhir --std-to-dhir --dhir-to-mpi
--lower-to-llvm`; the generated code does not call `MPI_Init`), link the result with a C driver that owns
`MPI_Init`/`MPI_Finalize`, and run it
under `mpirun -np 4`. Compile-only tests run just the dhir-opt passes they check.

| Tier | Where | What it covers |
|------|-------|----------------|
| 0 | `compile/` | FileCheck on dhir-opt output: partitioning, broadcast flags, depgraph and MPI lowering, plus negative checks. No MPI run. |
| 1 | `handwritten/` | One lowering feature per kernel (odd sizes, idle ranks, cost weights, broadcast, views, padding, …), checked numerically against a C reference. |
| 2 | `generated/blocks/`, `handwritten/matmul_relu` | Small composed blocks. `mlp` is exported from PyTorch into the lit output dir on every run; `tests/python/conformance.test` runs it again through `frontends/common/conformance.py`, at 8 ranks. |
| 3 | `models/` | Whole models: PyTorch → torch-mlir → DHIR → executable (ResNet-18, batch 5; a transformer block, batch 2 x 16 tokens). |
| 4 | `models/`, `models/matrix/` | Many kinds of model at moderate size, each for the ML lowering paths it adds, and a batch-by-rank matrix. What the compiler cannot do yet has known-limit tests ("Known limits" below). `.github/workflows/linalg-heavy-tests.yml` runs it, apart from tiers 0-3. |
| 5 | `models/` | Real-size models (ResNet-50, ViT-B/16, ConvNeXt-Tiny, Swin-T at 224 x 224) and runs on 16 ranks. Started by hand only (that workflow's `workflow_dispatch`), apart from the time budget of tier 4. |

Tiers are lit features (`// REQUIRES: tierN`), so a test's directory says what it tests, not its tier; the tiers
also have tests outside `tests/linalg` (below).
Tests of tiers 4 and 5 are left out of a run that does not select their tier, not reported as unsupported; so are
tests of tiers 0-3 when only tier 4 or 5 is selected. lit leaves tests out by file name, so a file name must not be
used in two tiers, nor both in `zoo/` and elsewhere (lit stops with an error if it is).

## The test directories

lit runs every test under `tests/` but those of the directories `tests/lit.cfg.py` leaves out (`config.excludes`):
the legacy suites `dhir` and `manual`, which have no RUN lines, and `configs` and `tools`, which hold the cluster
configs and the test tools. It also leaves out `linalg/zoo/`, the generated tests, unless `-Dzoo=1` is given ("The model
zoo" below).
- `linalg/`: this suite, the linalg path from bufferization to a running program (the table above).
- `affine/compile/` and `affine/runtime/`: the affine path (`--affine-to-dhir`, `--lower-replicate`,
  `--lower-converge`): FileCheck tests (tier 0) and small kernels run under MPI (tier 1). `random_kernels.test` runs
  kernels that `tests/tools/random_affine_kernels.py` makes up and compares them with the same loops in C; to check more
  of them by hand, give that script `--repeat`, and `--shrink` to reduce one that fails.
- `polybench/`: the Polybench kernels, through the affine path (tier 1). Each has a driver that compares the result with
  the same loops in C (`polybench.h` has the common part) and a check of how many of its loops are split.
- `shared/compile/` and `shared/runtime/`: what the two paths share, checked without either: the dialect's verifiers,
  schedules, the MPI and GPU lowering and cluster configs (tier 0), and the lowered MPI ops, hand-written tasks, the
  runtime and the profiler (tier 1; those that need some program run `linalg/handwritten/matmul_odd.mlir`).
- `harness/`: the tests of the test tools in `tests/tools`: `env.sh`, `driver_utils.h` and the mock GPU runtime, and of
  how lit reads `DHIR_KERNEL_OPT`, `DHIR_TASK_PARALLEL_MIN_WORK` and `DHIR_DISTRIBUTE_MIN_WORK`; and C tests of the runtime libraries (`runtime_hwloc.test`,
  `gpu_module_load.test`, `gpu_memory_random.test`).
- `python/`: the tests of the Python tools (below).

## The Python tools' tests (`tests/python`)

`tests/python` tests the Python tools themselves: those in `frontends/common`, the exporters' own code in
`frontends/<frontend>`, the Colab kit in `tools/colab`, and the switches of `tests/lit.cfg.py` for the generated tests.
A test that uses a tool to test the compiler on a model (`generated/blocks/mlp.test`, `models/`) is a compiler test and
stays with them.
- `test_<tool>.py`: unittest tests, run by a `.test` file each (`emit_driver_unit.test`, `bench.test`, `colab_kit.test`,
  ...). Most need only the standard library (tier 0); those that need numpy or torch are tier 2 and need the `torch`
  feature (`import_onnx.test`, which builds small ONNX models, also `onnx`).
- `bench_variance.test`, `emit_driver.mlir` and `emit_driver_compiles.test` (tier 0), and `bench_smoke.test` and
  `conformance.test` (tier 2), check what a tool prints or writes with FileCheck. `emit_driver_compiles.test` also
  needs `mpicc`, and the tier-2 ones torch, MPI and the build.

To run them alone:

```sh
lit -sv tests/python                               # tiers 0-2, with the tools the rest of the suite needs
lit -sv tests/python -Dtiers=0 -Dpython_tools=1    # what the no-build job of python-tools.yml runs: lit alone
```

In CI (`CI` set), lit stops when there is no `mpirun` or no `FileCheck`; `-Dpython_tools=1` lets it run without them,
and the tests that need them (features `mpi` and `filecheck`) are then UNSUPPORTED. The `no-build` job of
`.github/workflows/python-tools.yml` runs that command with only lit installed, and its `full` job runs all of
`tests/python`.

## Running

```sh
cmake -G Ninja -B build -DMLIR_DIR=... -DLLVM_DIR=... && ninja -C build dhir-opt dhir_runtime dhir_profile dhir_gpu dhir_mock_gpu
python3 -m pip install -r tests/linalg/requirements.txt
lit -sv tests -Dtiers=0,1,2,3      # what CI runs
```

`ninja -C build check-dhir` builds what the tests need and runs tiers 0 and 1 of the whole suite on that build, with its
output in `build/lit_output`. It uses the `lit` on `PATH`. lit takes more options from `LIT_OPTS`:
`LIT_OPTS="-j1 --filter=polybench" ninja -C build check-dhir`.

On a pull request, each part of the suite has its own CI workflow, so that a failure shows which part broke:
`linalg-tests.yml` (`linalg/` without `linalg/zoo/`, which `frontend-tests.yml` runs), `affine-tests.yml` (`affine/` and
`polybench/`), `shared-tests.yml` (`shared/` and `harness/`) and `python-tools.yml` (`python/`). They call
`lit-suite.yml`, which builds the compiler and runs the directories it is given; a new directory of tests must be added
to one of them.

Every workflow that builds with apt.llvm.org's MLIR installs it, and MPI, with the action in
`.github/actions/install-mlir`.

Tiers 2 and 3 need torch, torchvision and torch-mlir from `requirements.txt` (lit feature `torch`: without them,
those tests are UNSUPPORTED); tiers 0 and 1 only need `lit`. The generated tests of the `onnxzoo` frontend need
`requirements-heavy.txt` in these tiers too, for ONNX Runtime and the client of the Hugging Face Hub, and those of the `jax`
frontend an environment of their own, named by `DHIR_PYTHON_JAX` (`frontends/jax/README.md`).

The heavier tiers are selected on their own, and need `requirements-heavy.txt`:

```sh
python3 -m pip install -r tests/linalg/requirements-heavy.txt
lit -sv tests -Dtiers=4 -j2 --timeout=900 --time-tests    # what linalg-heavy-tests.yml runs
lit -sv tests -Dtiers=5 -j1 --filter NAME --time-tests    # by hand
```

`-j2` because every test runs 4 ranks (up to 8 in `models/matrix/`) of `OMP_NUM_THREADS` threads each. A tier-4 test
may take 6 minutes and 4 GB on 4 CPUs; anything bigger belongs to tier 5, whose tests run one at a time. Kernels
are compiled with `-O2` unless `DHIR_KERNEL_OPT` says otherwise (below). On a machine with a GPU,
`DHIR_CONFIG_KIND=gpu DHIR_GPU_RUNTIME=cuda` (below) runs the models of either tier on it; that has not been done yet.

The tests need `FileCheck`; the runtime tests also need `mpirun`, `mpicc`/`mpicxx`, clang, hwloc,
`mlir-translate` and `libmlir_c_runner_utils`. Open MPI and MPICH (or an MPICH-ABI derivative) both work: lit
detects which one `mpirun` belongs to (`tools/mpi_impl.sh`) and lowers for it. Build `dhir_runtime` against the
same MPI. CI runs the suite once with each.

To look for memory errors and undefined behaviour in dhir-opt and the run-time libraries, configure a build with
`-DDHIR_SANITIZERS="address;undefined"`, best with clang (`CC=clang CXX=clang++`, also set for lit, and `OMPI_CC=clang`
or `MPICH_CC=clang`), and run tiers 0 and 1 on it (`DHIR_BUILD_DIR`) with
`ASAN_OPTIONS=allow_user_poisoning=0:detect_leaks=0` and, for Open MPI, `OMPI_MCA_memory=^patcher`; the tools add the
link flags. A report fails the test.
`.github/workflows/sanitizer-tests.yml` does this, and `mlir-assertions.yml` runs the same tiers with an MLIR built with
assertions, which the packages CI otherwise uses do not have.

Useful environment variables (see `tests/lit.cfg.py` and `tests/tools/env.sh` for all of them):
- `DHIR_BUILD_DIR`: build tree holding `bin/dhir-opt` and `libdhir_runtime.a` (default `build/`).
- `DHIR_TEST_OUTPUT`: lit output dir (default `build/lit_output`). Each run's work dir goes under `work/`, and is kept on failure.
- `DHIR_KEEP_WORK=1`: keep every work dir (bufferized/lowered MLIR, `.ll`, binary).
- `DHIR_MODEL_CACHE`: export cache of tiers 3-5 and of the generated tests (default `~/.cache/dhir-models`; the generated
  tests use `<frontend>/<model>` in it). An export is made again when the scripts or the packages that made it change, or
  the file or the inputs in the manifest entry of a model that is a file.
- `DHIR_DOWNLOADS`: where the exporters of models that are files (`onnxzoo`) keep what they fetch (default
  `~/.cache/dhir-downloads`; in `onnxzoo/` there). A file that is missing is fetched again when its model is next exported.
- `DHIR_PYTHON`: Python for tiers 2-5 (default: the `python3` on `PATH`). `DHIR_PYTHON_<N>`: that of the frontends whose
  `frontend.toml` has `python = "<n>"`.
- `DHIR_KERNEL_OPT`: compiler flags for the lowered kernel (default `-O2`). `-O0` compiles it without optimization. For
  the scripts in `tests/tools`, a value that is set but empty means no flags, which is also `-O0`; lit takes an empty
  value as unset, so a workflow input left blank gives the default.
- `DHIR_MPI_IMPL`: `openmpi` or `mpich`, to override the detection. Tests can require it as a lit feature.
- `DHIR_CUDA_PATH`: a CUDA toolkit (else the one `ptxas` on `PATH` belongs to). Enables the optional tests that
  need `ptxas`, `fatbinary` or libdevice; without it, GPU tests compile kernels to PTX only. lit asks `ptxas`
  which architectures it assembles: CUDA 9 to 12 have sm_61, CUDA 10 and newer sm_75 (CUDA 13 dropped sm_50 to
  sm_72), and lit prints what it found ("CUDA toolkit features: ...").
- `DHIR_GPU_ARCH`: the GPU architecture of the GPU tests. The GPU configs in `tests/configs` (`1_gpu`, `2_gpu`,
  `2_mixed`, `3_hetero`) are for the cluster's GPUs (sm_61, Pascal), and that is the default; with another one
  (e.g. `sm_75` for Colab's T4) lit copies them with that architecture and the tests use the copies.
  The configs with several GPUs per node (`1_node_2_gpus`, `2_nodes_4_gpus`) are not retargeted, and
  `system_config_1_t4.json` describes Colab's Tesla T4 and is never retargeted; `gpu_sm61.mlir` and `gpu_t4.mlir`
  compile for each of the two whatever `DHIR_GPU_ARCH` is.
- `DHIR_PIPELINE`: override the dhir-opt flags. Runtime tests pick their cluster config per test (`--config`,
  default by `DHIR_CONFIG_KIND`, below); `DHIR_CONFIG` only applies to `tools/lower_linalg_to_llvmir.sh`.
- `DHIR_TASK_PARALLEL_MIN_WORK`: the least work of a loop nest that runs on several OpenMP threads (dhir-opt's
  `--task-parallel-min-work`; 0: every nest), added to the default `DHIR_PIPELINE`. The tests in `linalg/handwritten`
  and `shared/runtime`, whose nests are too small to get threads by default, use 0 unless it is set (their
  `lit.local.cfg`).
- `DHIR_DISTRIBUTE_MIN_WORK`: the work that a CPU node does in the time of one message between the nodes (dhir-opt's
  `--distribute-min-work`; 0: every op that can be split over the nodes is), added in the same way, and 0 in the same
  tests.
- `DHIR_CONFIG_KIND`: `cpu` (default), `hetero` or `gpu`: the cluster of every runtime test that names no config
  of its own, for its rank count: `configs/system_config_<np>_cpu.json`, the same with one GPU on node0 (rank 0
  sees a GPU, the others do not), or with one GPU on every node, of architecture `DHIR_GPU_ARCH`. Every workload
  (the handwritten kernels, the generated blocks, the models) then also runs on heterogeneous and GPU-only
  clusters. Tests whose expected output belongs to one cluster (exact MPI counts, node types, a CPU-side abort, the
  match against PyTorch in `tests/python/conformance.test`) name their config and run on it whatever the kind.
- `DHIR_MOCK_GPU_ASAN=1`: build the programs for the mock GPU runtime with AddressSanitizer (below).
- `DHIR_GPU_RESIDENCY`: what programs keep on the GPU between tasks (see the main README). The default keeps only
  verified links between adjacent launches. The test suite uses `all` unless the variable is set, as this tests the most: a forgotten copy shows only if data
  stays on the GPU.
- `DHIR_GPU_RUNTIME`: what the GPU kinds link: `mock` (default; see below) or `cuda`, MLIR's CUDA runtime wrappers
  (`DHIR_GPU_LDFLAGS`), on a machine with a GPU. With `cuda`, the drivers check every result:
  `DHIR_CONFIG_KIND=gpu DHIR_GPU_RUNTIME=cuda lit -sv tests -Dtiers=0,1,2,3` on a GPU node of the cluster runs
  the whole suite on its GPU.

GPU programs are tested without a GPU under a mock of MLIR's CUDA runtime wrappers (`tests/tools/mock_gpu`,
`build_and_run_mpi.sh --mock-gpu`): device memory is inaccessible to the host, every GPU call is logged, and kernels
do not run (what they would have computed reads as zeros), so those tests check the log of GPU calls, never the results: a driver prints `MOCK-GPU-DONE` instead
of comparing (checks that do not depend on what the kernels computed, which a driver passes to
`dh_finish_host`, such as memory growth, still fail the run; a test whose program launches no GPU kernel names a CPU
config, so its results are checked on every cluster kind), and a run fails if a rank touches device memory from the host or leaves it allocated.
It also fails if a task reads data on the device that the host has changed since, or if the host wrote a buffer whose
newer contents are on the device. Noticing that the host reads such a buffer needs AddressSanitizer: with
`DHIR_MOCK_GPU_ASAN=1`, programs for the mock are built with it, and such an access is a use-after-poison error
(clang's `compiler-rt` must be installed). `DHIR_MOCK_GPU_MEMORY=BYTES` limits the mock device's memory. For a config
with several GPUs per node, set `DHIR_FAKE_GPU_COUNT` to that number: the mock then has as many devices, stops a rank
that uses one before `libdhir_gpu` chose it, and names the device in the log's lines, except for the first.
`DHIR_MOCK_GPU_CAPABILITY=6.1` gives it a compute capability, which programs then check; without it, they run whatever
GPU they were built for. The random test of libdhir_gpu's device memory (`tests/harness/gpu_memory_random.c`) has a
device of its own that does compute.
`--gpu` links the real runtime (`DHIR_GPU_LDFLAGS`) instead. The models have run on real GPUs (T4s on Colab and Kaggle,
through `tools/colab`): `GPU_PERFORMANCE.md` has their results and timings. The CI workflow
`.github/workflows/gpu-mock-tests.yml` runs the whole suite under the mock, with MPICH (Ubuntu 26.04's Open MPI crashes
on MPMD launches), in six jobs: on `hetero` and on `gpu` clusters, each with three CUDA toolkits: the cluster's (sm_61,
CUDA 9.0), sm_61 with CUDA 12.9, and Colab's (sm_75, CUDA 13.0). The toolkits' `ptxas`, `fatbinary` and libdevice come
from NVIDIA's package repositories (`tests/tools/fetch_cuda_toolkit.sh VERSION DIR`, pinned by SHA-256, nothing
installed), and no test may be unsupported. One toolkit's two jobs run tier 1 again with `DHIR_MOCK_GPU_ASAN=1`. The
`gpu` jobs also run the Colab kit's checks under the mock (`tools/colab/run_gpu_checks.sh --mock`; outside Colab its
report and logs go to `build/colab-checks`).

For timings and per-rank MPI tables (not part of the suite), see "Benchmarking" in `frontends/README.md`
(`frontends/common/bench.py`; `tests/python/bench_smoke.test` checks its output format).

## Regenerating

Apart from the tests in `zoo/` (below), nothing generated is committed. Models come from the exporters in `frontends/`
(see `frontends/README.md`), which build them, or, for `onnxzoo`, fetch their files, and their C drivers are generated
from the entry function's signature by `frontends/common/emit_driver.py`:
- The hand-written tests of tier 2: exported into the test's `%t` dir on every run.
- Tiers 3-5 and the generated tests: exported into `DHIR_MODEL_CACHE`, and skipped while the export there is current.
- `*_onnx` tests take the same models through ONNX (`frontends/onnx/`); they need the `onnx` lit
  feature, which `onnx` and `onnxscript` from `requirements.txt` provide.

## The model zoo (`zoo/`)

`zoo/<frontend>/` has tests that `frontends/common/gen_tests.py` writes from the frontends' manifests
(`frontends/<frontend>/models.toml`). Do not edit them: change the manifest and run the script. lit leaves them out unless
`-Dzoo=1` is given, and then runs those of the frontends in `-Dfrontends` (default `torch,onnx`):

```sh
lit -sv tests/linalg/zoo -Dzoo=1 -Dfrontends=tosa -Dtiers=2,3 -j1
```

With `-Dtiers=4`, that also runs the models a manifest marks `local = false`: those too big for a machine with 2 cores and
8 GB, or on more than 4 ranks. `--filter NAME` selects tests, and
`python3 frontends/common/conformance.py --from-manifest --tier 4 --local-only` runs only the models that fit (with
`--work DIR`; also the hand-written tests' models).
`.github/workflows/frontend-tests.yml` runs them in CI. `frontends/README.md` describes the manifests, how to add a model or a
frontend, and the workflows.

## Unsupported models

Models in the manifests that do not work yet (`status = "unsupported"`). They have no generated test; the stages are those
of "Known limits" below, which has the hand-written tests that check a limit.

| Stage | Op / pattern | Models | Frontend |
|-------|--------------|--------|----------|
| export | 64-bit integers of the relative position buckets, cast to 16 bits | `t5_tiny` | tosa |
| export | `torch.aten.slice.Tensor`, from the `torch.roll` that shifts the windows | `swin_small_cfg` | tosa |
| dhir-bufferize | `tm_tensor.sort`, from `torch.topk` and `torch.sort` | `topk`, `sort` | torch |
| dhir-bufferize | `tm_tensor.scan`, from `torch.cumsum` | `cumsum` | torch |
| dhir-bufferize | `tm_tensor.scatter`, from `scatter_add` and `index_put` | `scatter_add`, `index_put` | torch |
| dhir-bufferize | `scf.for` over the steps, with the hidden state as an iteration argument | `gru`, `lstm` | onnx |
| export | `QLinearAdd` of ONNX Runtime's own operators, whose results have no type for the importer | `resnet50_v1_12_int8` | onnxzoo |
| lower-to-llvm | 611 linalg ops on 16 ranks: out of memory | `efficientnet_b0_b24` | torch |
| export | `stablehlo.scatter`, `stablehlo.sort`, `stablehlo.while`, `stablehlo.case` and `stablehlo.fft` have no lowering to linalg | `jax_ops_scatter`, `jax_ops_sort`, `jax_ops_topk`, `jax_ops_while`, `jax_ops_random`, `jax_ops_cond`, `jax_ops_fft`, `kh_mixtral_tiny`, `kh_fnet_tiny` | jax |
| export | a tensor filled slice by slice: torch-mlir's lowering to StableHLO runs out of memory | `swin_small_cfg` | torch_stablehlo |
| compare | `linalg.matmul` on `bf16` rounds after every addition, JAX once | `jax_ops_bfloat16` | jax |
| lower-to-llvm | 2273 `linalg.generic` ops on 4 ranks: out of memory with an address space of 6 GB; without a limit, killed at 4 GB of RAM plus 3 GB of swap | `keras_nasnet_mobile` | jax |

## Known limits found by the model tests

What the compiler (or torch-mlir) cannot do yet with a model of tiers 4-5. Each has a test with the reason in its
`KNOWN-LIMIT` line. The test is either marked `XFAIL`, or runs the failing step under `not` and checks its diagnostic
with FileCheck (its `LIMIT:` lines), as `efficientnet_b0_b24.test` does: such a test passes while the
limit stands, and fails if the step fails in another way, an earlier step fails, or the step starts to work.
Stages: export, dhir-bufferize, linalg-to-dhir, std-to-dhir, dhir-to-mpi, lower-to-llvm, clang, run, compare (wrong
numbers), mock GPU.

| Model | Frontend | Failing stage | Op / pattern | Diagnostic | Test |
|-------|----------|---------------|--------------|------------|------|
| `efficientnet_b0_b24` | torch | lower-to-llvm | 611 linalg ops on 16 ranks | `dhir-opt`: out of memory (2.2 GB on 4 ranks, over 5.6 GB on 8, over 12 GB on 16) | `models/efficientnet_b0_b24.test` |

## Tier-4 timings

One run each on a machine with 2 cores, 4 threads and 7.5 GB of memory, with Open MPI 5.0.11, LLVM 23.1.5, 4 ranks with
`OMP_NUM_THREADS=2`, kernels compiled without optimization (`DHIR_KERNEL_OPT=-O0`; the default is now `-O2`, which takes
longer to compile and runs faster). Compile is everything from the exported MLIR to
the program; run is `mpirun`, including reading the inputs and comparing the outputs. Peak RSS is the largest process of
export, compile and run.

| Model | Source | Params | MLIR MB | Export s | Compile s | Run s (np 4) | Max abs diff | Peak RSS |
|-------|--------|--------|---------|----------|-----------|--------------|--------------|----------|
| `resnet18_224` | torchvision | 11.69 M | 94 | 7.8 | 58 | 41.5 | 3.6e-06 | 2.4 GB |
| `mobilenet_v2` | torchvision | 3.50 M | 29 | 8.2 | 56 | 14.1 | 3.2e-06 | 1.5 GB |
| `mobilenet_v3_small` | torchvision | 2.54 M | 21 | 6.8 | 48 | 3.5 | 8.9e-08 | 1.5 GB |
| `efficientnet_b0` | torchvision | 5.29 M | 43 | 9.6 | 91 | 16.7 | 8.3e-07 | 2.2 GB |
| `regnet_x_400mf` | torchvision | 5.50 M | 45 | 9.9 | 99 | 14.3 | 2.3e-05 | 2.6 GB |
| `lraspp_mbv3` | torchvision | 3.22 M | 26 | 7.5 | 98 | 6.5 | 5.4e-06 | 2.6 GB |
| `deeplabv3_mbv3` | torchvision | 11.02 M | 89 | 11.2 | 154 | 28.3 | 1.0e-05 | 3.1 GB |
| `convnext_small_cfg` | torchvision | 0.93 M | 8 | 4.1 | 17 | 1.5 | 6.6e-07 | 0.5 GB |
| `vit_tiny` | torchvision | 2.74 M | 22 | 4.8 | 51 | 6.0 | 1.1e-06 | 1.3 GB |
| `norm_zoo` | torch.nn | 0.02 M | 0.2 | 3.4 | 2 | 1.3 | 8.1e-06 | 0.5 GB |
| `convt_decoder` | by hand | 0.06 M | 1 | 2.9 | 1 | 3.6 | 1.8e-07 | 0.5 GB |
| `mlp_wide` | torch.nn | 8.39 M | 67 | 3.5 | 25 | 7.3 | 2.0e-06 | 1.4 GB |

The whole tier takes 17 minutes there with `-j2`: 18 minutes of test time for the models and 15 for
`models/matrix/`, two tests at a time. Nearly all of it is compile time, and most of that is
`mlir-translate`, whose time grows faster than the number of ranks: for `vit_tiny` 40 s of 50 s at 4 ranks, 149 s of 176 s at 8.

## Tier-5 results

One run each on the same machine, one at a time, with `DHIR_KERNEL_OPT=-O2`; `OMP_NUM_THREADS` is 2 on 4 ranks and 1 on 16. Link
is the `mpicxx` command, which also compiles the kernel. Memory was capped at 5.5 GB plus swap, so a peak near that may be
higher elsewhere.

| Model | Params | Ranks | MLIR MB | Export s | dhir-opt s | mlir-translate s | Link s | Peak RSS | Run s | Result (max abs diff) |
|-------|--------|-------|---------|----------|------------|------------------|--------|----------|-------|-----------------------|
| `resnet50_224` | 25.56 M | 4 | 205 | 20 | 11 | 155 | 109 | 5.6 GB | 15 | PASS, 4.9e-05 |
| `vit_b16_224` | 86.57 M | 4 | 693 | 19 | 32 | 363 | 104 | 5.5 GB | 133 | PASS, 5.0e-06 |
| `convnext_tiny` | 28.59 M | 4 | 229 | 13 | 18 | 131 | 47 | 3.6 GB | 20 | PASS, 2.1e-06 |
| `resnet18_224_b32` | 11.69 M | 16 | 94 | 11 | 19 | 101 | 55 | 3.6 GB | 61 | PASS, 3.2e-06 |
| `swin_t` | 28.29 M | 4 | 227 | 11 | - | - | - | - | - | not run yet |
| `efficientnet_b0_b24` | 5.29 M | 16 | 43 | 14 | out of memory (> 12 GB) | - | - | - | - | known limit: lower-to-llvm |
