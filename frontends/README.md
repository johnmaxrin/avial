# Frontends

Scripts that bring models from ML frameworks into DHIR, and the harness that checks the result
against the framework. Framework code lives only here, in Python; `dhir-opt` reads the MLIR they
write.

```
frontends/
  torch/export.py         PyTorch -> tensor-level MLIR (torch-mlir), inputs, golden outputs
  torch/models.py         the models export.py knows by name
  onnx/import_onnx.py     ONNX file -> tensor-level MLIR (torch-mlir's ONNX importer)
  onnx/export.py          a torch/models.py model through torch.onnx.export and import_onnx.py
  onnxzoo/export.py       an ONNX file of the ONNX Model Zoo, with ONNX Runtime's results, through import_onnx.py
  tosa/export.py          a torch/models.py model through torch-mlir's TOSA and MLIR's lowering of it to linalg
  jax/export.py           JAX, Flax and Keras models -> StableHLO -> tensor-level MLIR (torch-mlir's StableHLO passes)
  jax/models.py           the models it knows by name
  torch_stablehlo/export.py  a torch/models.py model through torch-mlir's StableHLO and the same passes
  <frontend>/frontend.toml  what the tools need to know of a frontend ("The registry" below)
  <frontend>/models.toml  the models it is tested on ("The manifests" below)
  <frontend>/README.md    how it works, its models' status, and what it cannot do yet
  common/artifacts.py     the files an exporter writes, golden-output checks, export cache
  common/stablehlo_to_linalg.py  the passes that lower StableHLO to linalg, for the jax and torch_stablehlo exporters
  common/emit_driver.py   C driver for a model's entry function, from its signature
  common/conformance.py   models x rank counts: export, compile, run, compare
  common/bench.py         models x rank counts x threads: per-rank MPI tables and timings
  common/bench_variance.py  repeated bench.py runs: mean, min, max and CV of each timing
  common/bench_compare.py  the timings of the same models through several frontends, side by side
  common/frontends.py     reads the registry
  common/manifest.py      reads and checks the manifests, and plans the CI jobs
  common/gen_tests.py     writes the lit tests of the models in the manifests
  common/ci_summary.py    one table of the results of those CI jobs
```

## Contract between a frontend and the rest

A frontend writes, for a model `NAME`, into one directory:

| File | Contents |
|------|----------|
| `NAME.mlir` | tensor-level module (Linalg on tensors, plus `arith`, `math`, `tensor`); entry function `@NAME`, static shapes |
| `NAME.in<i>.bin` | input `i`: raw, little-endian, row-major |
| `NAME.expected<j>.bin` | what the framework computes for result `j`, same layout |
| `NAME.json` | entry function, input and result shapes and dtypes, tolerances (`rtol`, `atol`), frontend and versions |

A frontend is a directory `frontends/<frontend>/` with an `export.py` that takes
`--model NAME --out DIR`, writes the files above into `DIR`, and exits non-zero with an
`error:` line when it cannot; `conformance.py --frontend <frontend>` runs it so. Its `frontend.toml` registers it.

The entry function takes and returns only tensors of `f32`, `f64`, `i64`, `i32`, `i16`, `i8` or
`i1` (stored one byte per element), without encodings, and its name is a C identifier.
`emit_driver.py` needs only `NAME.mlir`: after bufferization as the tests do it
(`dhir-opt --dhir-bufferize`), the entry function takes every input and then every result as a
memref descriptor, which the generated driver passes. A new frontend that writes
these files gets the driver and the conformance runs for free, and with a manifest also tests, CI jobs and benchmarks.

Float results are compared with `rtol = atol = 1e-4`, integers exactly. A model of `torch/models.py` that needs
something else declares it with the `checks` decorator: its tolerances, which the golden checks and the driver then
use, and for indices taken from floats (argmax, topk) the margin by which each row's winners must be ahead, without
which the export fails. A model that is a file declares its tolerances in its manifest entry (`checks`, below):
the generated tests and `--from-manifest` pass them to the driver, while the export's own checks and `NAME.json` keep the
defaults.

### Inputs and results across ranks

The generated driver reads the same input files on every rank. If every
caller of a model guarantees that all logical elements of an input are
initialized identically on every rank at entry, the frontend can mark that
argument, for example `%x: tensor<16x16xf32> {dhir.replicated}`.
[`dhir-bufferize`](../tests/linalg/compile/bufferize_dealloc.mlir) carries
the unit attribute to the ranked memref. Leave it off when only the root
has the input or when the argument holds uninitialized result storage.

The compiler can skip a broadcast based on this promise. The runtime never
compares input values across ranks. The alias guard checks address ranges.
A write through a potentially overlapping argument can invalidate the
promise before a later read. See the [schedule contract](../README.md#schedule-inputs-and-results).

`emit_driver.py --compare-on root` (the default) checks complete results
on the rank mapped to **logical node zero**. The driver queries the runtime
map after the model call. On homogeneous CPU runs this is MPI rank 0.
A model without a schedule runs locally and the driver checks rank 0.
Use `--compare-on all` only when the program makes the full results
available on every rank. Replicating an input gives no such output guarantee.

## The registry

Every directory `frontends/<frontend>/` with a `frontend.toml` is a frontend. `conformance.py`, `bench.py`, lit and CI
know the frontends from there; `common/frontends.py` describes the fields and checks them.

```toml
name = "tosa"                 # the directory's name
description = "..."           # one line
exporter = "export.py"        # the script with the contract's command line (default export.py)
models_from = "torch"         # the frontend whose models.py it exports in another way; "" if it has its own models
python = "default"            # or a lower-case name, e.g. "jax": the exporter runs with the interpreter in $DHIR_PYTHON_JAX
requirements = "tests/linalg/requirements-heavy.txt"   # what CI installs for it
probe = ["torch", "torch_mlir"]   # what the exporter imports; without them, its tests are UNSUPPORTED (in CI, an error)
uses = []                     # files outside its directory that the exporter uses, for CI (default none), such as
                              # "frontends/onnx/import_onnx.py"; not those of common/ and of models_from
golden = "torch"              # what computes the expected outputs: torch, onnxruntime or jax. For the reader: no tool uses it
```

A frontend whose packages cannot share the environment of the others has an interpreter of its own (`python = "jax"`). In CI,
the jobs of that frontend run everything with it, so its requirements file must also have `lit` and `psutil`. If there is a
`NAME-no-deps.txt` beside a requirements file `NAME.txt`, CI installs it afterwards with `pip install --no-deps`, for a
package that requires more than the frontend needs (`jax/requirements-no-deps.txt`).

## The manifests

`frontends/<frontend>/models.toml` has one `[[model]]` table for each model, or for each set of rank counts it is tested on, also
for those with a hand-written test. A frontend without models yet has an empty file.

```toml
[[model]]
name = "resnet18"             # names the test; model = "..." if the builder in models.py has another name
source = "torchvision resnet18(weights=None), through TOSA"
upstream = "https://github.com/pytorch/vision"
tier = 3                      # 2 to 5 for a generated test, as it exports a model
np = [4]                      # rank counts, each with a tests/configs/system_config_<N>_cpu.json
local = true                  # false: not for a machine with 2 cores and 8 GB (peak_rss_gb over 3, more than 4 ranks, or
                              # tier 5); --local-only leaves it out
bench = true                  # frontend-bench.yml times it
hetero = true                 # also a test on a cluster with a GPU node, under the mock GPU runtime
peak_rss_gb = 1.64            # the largest process of export, compile and run, on a machine with 2 cores
seconds = 58                  # export, compile and run on that machine; CI packs its jobs by it
```

`common/manifest.py` describes all fields: a model's own tolerances (`checks`), the file of a model that is not in a
`models.py` (`url`, `revision`, `sha256`, ...), and `test`, the path of a hand-written test. A model that does not work yet
stays in the manifest with `status = "unsupported"`, the `stage` where it stops and the first line of the `diagnostic`; it
has no test. The entries of one model must have the same `checks`, since `--from-manifest` (below) runs it once for all of
them. An exporter that downloads model files must keep them in `$DHIR_DOWNLOADS` when it is set: CI caches that directory.
The cache's key is made of the checksums, and it may also restore files of earlier manifests, so a file's path there must
depend on its checksum and nothing else.

```sh
python3 frontends/common/manifest.py check                       # validates every manifest
python3 frontends/common/manifest.py list --frontend torch --tier 4
python3 frontends/common/conformance.py --from-manifest --frontend tosa --tier 2,3 --local-only --work /tmp/conf --report results.md
python3 frontends/common/bench.py --from-manifest --bench-only --frontend tosa --work /tmp/bench-work --out /tmp/bench
```

With `--from-manifest`, `conformance.py` and `bench.py` take the models that pass, and the rank counts, from the manifests
(`--frontend`, `--tier`, `--filter` and `--local-only` choose among them), and also write their rows as JSON:
`conformance.py` beside its `--report` file, with the suffix `.json`, and `bench.py` as `summary.json` in `--out`. They name
the unsupported models they leave out; `conformance.py --from-manifest --unsupported` runs those, and fails unless each still
fails as its entry says (one that times out or is killed first counts against it too). It does not limit their memory, and
three of them fail as recorded only under a limit: `efficientnet_b0_b24`, `keras_nasnet_mobile` and `swin_small_cfg` through
`torch_stablehlo`. Leave them out with `--local-only` (which also leaves out `resnet50_v1_12_int8`), or run one alone,
selected with `--filter`, in a shell with the limit that its entry or test names (`ulimit -v`, in KB).

## The generated tests

`common/gen_tests.py` writes a lit test for every model that has no hand-written one, into
`tests/linalg/zoo/<frontend>/`. They are committed; a test in `tests/python` fails if they are not what the manifests give.
Other runs of lit leave them out. Two switches select them:

- `-Dzoo=1` adds the generated tests (default 0).
- `-Dfrontends=torch,onnx` names the frontends whose generated tests run (default `torch,onnx`). lit prints which it leaves
  out.

```sh
lit -sv tests/linalg/zoo -Dzoo=1 -Dfrontends=tosa -Dtiers=2,3 -j1
lit -sv tests/linalg/zoo -Dzoo=1 -Dfrontends=tosa -Dtiers=3 -j1 --filter resnet18
```

lit does not know which models are too big for a small machine: with `-Dtiers=4` it also runs those with `local = false`.
To leave them out, select tests with `--filter`, or run the models without lit:
`conformance.py --from-manifest --frontend FE --tier 4 --local-only`.

## Adding a model

1. Add its builder to the `models.py` of the frontend (`MODELS` must stay one dict literal), or have the exporter find its
   file by the `url`, `revision` and `sha256` of the entry. A builder of `torch/models.py` that uses transformers or timm also
   goes into `MODEL_PACKAGES` in `torch/exporting.py`, or its export fails.
2. Add a `[[model]]` table to the frontend's `models.toml`; an entry in a frontend with `models_from` takes the same builder
   through that frontend.
3. Run it: `conformance.py --from-manifest --frontend FE --filter '^NAME$' --work DIR`. With an empty `DIR`, so that it
   exports the model, and under GNU time (`/usr/bin/time -v python3 ...`), "Maximum resident set size" is the entry's
   `peak_rss_gb` (the largest process) and the elapsed time its `seconds`; the `seconds` that `conformance.py` prints leave out
   the export. Set `local = false` if it does not fit a small machine, or the stage and diagnostic if it does not work.
4. Run `common/gen_tests.py`, and commit the test with the entry.
5. Add it to the status in the frontend's README, and count it in "Frontend status" below (a test compares the counts with
   the manifests); if it does not work, also to "Unsupported models" in `tests/linalg/README.md`.

## Adding a frontend

1. Write `frontends/<frontend>/export.py` (the contract above; `common/artifacts.py` writes the files, checks the expected
   outputs and skips exports that are current).
2. Write its `frontend.toml`. New packages go into the requirements file it names.
3. Write its `models.toml`, as above, and its `README.md`, and add its line to "Frontend status" below.
4. Add unit tests for what the exporter does beyond calling its framework to `tests/python`.

No workflow has to change: CI plans its jobs from the registry and the manifests.

## CI

- `.github/workflows/frontend-tests.yml` runs the generated tests, packed into jobs of at most 40 minutes of tests
  (`manifest.py ci-matrix`), with Open MPI and with MPICH: on a pull request tiers 2 and 3 of every frontend, and tier 4
  of the frontends it affects: those whose directory, generated tests or requirements it changes, or a file their
  `frontend.toml` lists in `uses`, those whose models come from a frontend whose Python files it changes, and all of
  them if it changes `frontends/common`, `tests/lit.cfg.py`, `tests/configs`, `tests/tools`, an action or the workflow
  (`.md` files never count); every week all of tier 4, and the tests with a GPU node under the mock GPU runtime; when
  started by hand, the frontends, tiers and models asked for, the only way to run tier 5. The summary page has one table
  of all jobs, and each job's log, results and conformance reports are in its `zoo-results-*` artifact.
- `.github/workflows/frontend-bench.yml`, every week or by hand, runs `bench.py --from-manifest --bench-only` for all
  frontends of the same models, on one machine if they share a Python environment, and then compares them with
  `common/bench_compare.py` (each model's time per call through each frontend, and the ratio to the frontend its builder
  belongs to). It checks results, never timings.
- `.github/workflows/frontend-unsupported.yml`, every month or by hand, runs `conformance.py --from-manifest --unsupported
  --local-only`, and fails if a model recorded as unsupported no longer fails as its entry says: it may work now.
- The hand-written model tests run in `linalg-tests.yml` and `linalg-heavy-tests.yml`, and the tools' tests in
  `python-tools.yml`.

The three `frontend-*.yml` workflows set a job up with `.github/actions/setup-dhir`: MLIR and MPI, a Python environment,
and a build of `dhir-opt`.

## Usage

An exporter needs the packages in the requirements file that its `frontend.toml` names; for `torch`, `onnx`, `tosa` and
`torch_stablehlo`, `tests/linalg/requirements.txt` is enough, except for models that take more
(`tests/linalg/requirements-heavy.txt`). `onnxzoo` needs `requirements-heavy.txt` for every model: ONNX Runtime computes its
expected outputs, and the client of the Hugging Face Hub fetches its files. `jax` has an environment of its own, made of two
files ([`jax/README.md`](jax/README.md)).

```sh
python3 frontends/torch/export.py --model resnet18 --out /tmp/r18
python3 frontends/common/emit_driver.py /tmp/r18/resnet18.mlir -o /tmp/r18/driver.c
bash tests/tools/build_and_run_mpi.sh /tmp/r18/resnet18.mlir --driver /tmp/r18/driver.c --np 4 -- /tmp/r18/resnet18

python3 frontends/common/conformance.py --models mlp,resnet18,transformer_block --np 4,8 --work /tmp/conf --report results.md
```

Every exporter writes linalg on tensors, the only input the DHIR pipeline takes; `torch/export.py` gets it as torch-mlir's
`linalg-on-tensors` output type.

## Benchmarking

`common/bench.py` times models and writes the per-rank tables of the paper (MPI Send/Recv/Barrier
counts and times, other MPI calls, bytes, GPU memcpy count and time, GPU sync time, wall time). It
needs the profiler library: `ninja -C build dhir-opt dhir_runtime dhir_profile`. The GPU columns come
from `libdhir_gpu`, which programs with GPU tasks link: the profiler waits for the kernels before each
copy, which counts as GPU sync, and then for the copy, which is the GPU memcpy time. So GPU sync is
mostly the kernels' time, as far as the host waited for it; the `gpu_sync_n` field of the `DHIR_PROF`
lines counts the waits. Without the profiler, the host waits only when it needs what the GPU has
computed, so a program can be faster than its profile. How much is copied depends on `DHIR_GPU_RESIDENCY`
(default: everything, for every task; see the main README). `bench.py` itself runs on CPU nodes only; the
Colab kit (`tools/colab`) times the models on GPUs, with every setting. For CPU-only programs the GPU columns are `n/a`.

```sh
python3 frontends/common/bench.py --models mlp,resnet18,transformer_block --np 1,2,3,4 --threads 1,2 \
    --iters 10 --warmup 2 --work /tmp/bench-work --out /tmp/bench
python3 frontends/common/bench.py --frontend onnx --models resnet18 --np 3,6 --threads 1 --work /tmp/bench-work --out /tmp/bench-onnx
```

- Each model is exported once into the model cache (`--cache`, default `$DHIR_MODEL_CACHE` or
  `~/.cache/dhir-models`, as the tier-3 tests do; with `--from-manifest` in `<frontend>/<model>` there, as the generated tests
  do), compiled once per rank count with the PMPI profiler
  (`tests/tools/build_and_run_mpi.sh --profile --build-only`) and the config
  `tests/configs/system_config_<N>_cpu.json` (1, 2, 3, 4, 6, 8, 16, 32 and 64 ranks), and run once per
  thread count with `OMP_NUM_THREADS`.
- Every run checks the first call against the framework's output, times it alone (it includes
  one-time setup), makes `--warmup` more calls, resets the profiler's counters and times `--iters`
  calls. The per-call time of a run is the slowest rank's mean.
- `--out` gets `summary.md`/`summary.csv` (per model: ranks x threads -> per-call ms, first call, speedup
  over 1 rank x 1 thread, MPI's share of the time; and the environment: git SHA, host, CPU, cores, MPI,
  kernel flags, OpenMP settings, binding) and per run `<model>_<frontend>_np<N>_t<T>.log` (raw output, with one
  `DHIR_PROF,` line per rank), plus `.md/.csv` (per-rank table) for each run that passed. `summary.csv`
  keeps the times as the driver printed them; `summary.md` rounds them.
- Ranks are bound when ranks x threads fit the physical cores (Open MPI `--map-by slot:PE=<threads>
  --bind-to core`, MPICH `-bind-to core:<threads>`), else the hardware threads; otherwise the run is
  unbound and marked oversubscribed. `DHIR_MPIRUN_FLAGS`, if set, goes to mpirun ahead of these
  flags. Runs where the batch is smaller than the rank count (ResNet-18: batch 5; transformer block:
  batch 2) are marked: an op is split along the outermost dimension of its output that is larger than 1,
  and where that is the batch, some ranks get no part of it. With a batch of 1, the next dimension, such
  as the channels, is split instead.
- Kernels are compiled with `-O2`, or the flags in `DHIR_KERNEL_OPT` or `--kernel-opt=FLAGS` (e.g.
  `--kernel-opt=-O0`).
- `OMP_WAIT_POLICY` is chosen per run, unless it is set: `active` when ranks x threads fit the hardware threads
  bench.py may use, so that a small loop does not wait for sleeping threads to wake up, and `passive` when they do
  not, since spinning threads would then take the CPUs other ranks need. The summary has it for each run.
- `DHIR_TASK_PARALLEL_MIN_WORK=N`, if set, compiles with `--task-parallel-min-work=N`, the least work of a loop nest that
  runs on several threads; the summary has it. Run bench.py once per value (each with its own `--out`) to compare several.
- `DHIR_DISTRIBUTE_MIN_WORK=N`, if set, compiles with `--distribute-min-work=N`, the work that a CPU rank does in
  the time of one message between the ranks: an op is split if that saves more than its messages cost (0: every op that
  can be). The summary has it.
- To time one thread per rank against the compiler's own threading, compile with
  `DHIR_PIPELINE="... --task-parallel-loops=false"` (see `tests/tools/env.sh`).

The profiler alone: `build_and_run_mpi.sh --profile` links `libdhir_profile.a`; a driver calls
`dh_bench_begin`/`dh_bench_end` (`tests/tools/driver_utils.h`) or `dhir_prof_reset`/`dhir_prof_report`
(`libs/dhirProfile.h`), and `emit_driver.py --bench ITERS --warmup W` generates such a driver.

`common/bench_variance.py --title TITLE [--csv OUT] RUN_DIR...` summarises several `bench.py --out`
directories: per model x ranks x threads, the runs that passed, the mean, min and max per-call time, its
coefficient of variation, and the runs that failed. The CI workflow `.github/workflows/linalg-bench.yml`,
started by hand (`workflow_dispatch`; its inputs change the grid and repeats), runs the grid above on three
runners, twice on each, plus 1 thread per rank with `--task-parallel-loops=false`, and puts the variance
tables in the run's summary page; every run's own tables are in its `bench-runner-*` artifact. It checks results but not timings: CI runners
are shared and vary, and the job is there to measure by how much.

## ONNX

`onnx/export.py --model NAME --out DIR` writes the same files as the torch exporter (and keeps
`NAME.onnx` beside them), with the inputs and golden outputs PyTorch computes. Both frontends are
checked against the same PyTorch outputs, so `conformance.py --frontend onnx` and `--frontend torch`
give tables that can be compared row by row; their exports go to separate `WORK/<frontend>/` dirs.

For an ONNX file that does not come from `torch/models.py`, `onnx/import_onnx.py model.onnx --name NAME -o NAME.mlir`
writes the module only; the `.bin` inputs and golden outputs come from whatever ran the model. The import upgrades a
model below opset 20 (`--opset`) and needs static input shapes: `--fix-dims INPUT=D0,D1,...` gives them to an input
with symbolic dimensions. `--fold-constants` first computes what depends only on constants, such as shapes and masks.
The import warns of what would make a wrong or dynamic module: an input that is still not static, shapes that
contradict each other, and values whose shape cannot be inferred, or only in part. The `onnxzoo` frontend uses the
import for the files in its manifest, and also makes their inputs and expected outputs; it does not fold constants,
which none of them needs.

## Frontend status

Entries of each manifest: those that pass and fit a small machine, those that pass with `local = false`, which CI runs, and those
that do not work yet. Each frontend's README has the models or says where they are; `common/manifest.py list` prints them all.

| Frontend | Passing | CI-only | Unsupported |
|----------|---------|---------|-------------|
| [`torch`](torch/README.md) | 49 | 18 | 6 |
| [`onnx`](onnx/README.md) | 18 | 1 | 2 |
| [`onnxzoo`](onnxzoo/README.md) | 13 | 4 | 1 |
| [`tosa`](tosa/README.md) | 20 | 1 | 2 |
| [`jax`](jax/README.md) | 37 | 2 | 11 |
| [`torch_stablehlo`](torch_stablehlo/README.md) | 16 | 0 | 1 |

Eleven of the CI-only models have not passed anywhere yet: tier 5 runs only when started by hand. They are `swin_t`,
`bert_base`, `gpt2_small`, `swin_tiny_timm`, `r3d_18`, `maxvit_t` and `inception_v3` through torch, `swin_t` through ONNX,
`resnet50_v1_12` of `onnxzoo`, `regnet_x_400mf` through TOSA, and `keras_resnet50` of `jax`.

## Model status of the torch frontend

The models with a generated test are in [`torch/README.md`](torch/README.md), these are the ones with a hand-written test:

| Model | Status |
|-------|--------|
| `mlp` | passes; tier 2 (`mlp.test` at 4 ranks, `tests/python/conformance.test` at 8) |
| `argmax_head` | passes; tier 2 (`argmax_head.test`, 4 ranks): `mlp`, then `torch.argmax(logits, dim=1)`, an int64 output |
| `max_dim` | passes; tier 2 (`max_dim.test`, 4 ranks): `torch.max(x, dim=1)`, values and int64 indices |
| `resnet18` | passes; tier 3 (`resnet18.test`, 4 ranks) |
| `transformer_block` | passes; tier 3 (`transformer_block.test`, 4 ranks) |
| those of tiers 4 and 5 | outcomes, timings and known limits in `tests/linalg/README.md` |
