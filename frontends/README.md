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
  common/artifacts.py     the files an exporter writes, golden-output checks, export cache
  common/emit_driver.py   C driver for a model's entry function, from its signature
  common/conformance.py   models x rank counts: export, compile, run, compare
  common/bench.py         models x rank counts x threads: per-rank MPI tables and timings
  common/bench_variance.py  repeated bench.py runs: mean, min, max and CV of each timing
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
`error:` line when it cannot; `conformance.py --frontend <frontend>` runs it so.

The entry function takes and returns only tensors of `f32`, `f64`, `i64`, `i32`, `i16`, `i8` or
`i1` (stored one byte per element), without encodings, and its name is a C identifier.
`emit_driver.py` needs only `NAME.mlir`: after bufferization as the tests do it
(`dhir-opt --dhir-bufferize`), the entry function takes every input and then every result as a
memref descriptor, which the generated driver passes. A new frontend (ONNX, JAX, ...) that writes
these files gets the driver and the conformance runs for free.

Float results are compared with `rtol = atol = 1e-4`, integers exactly. A model of `torch/models.py` that needs
something else declares it with the `checks` decorator: its tolerances, which the golden checks and the driver then
use, and for indices taken from floats (argmax, topk) the margin by which each row's winners must be ahead, without
which the export fails.

## Usage

The exports need the Python packages in `tests/linalg/requirements.txt`, as the tier-2 and tier-3 tests do.

```sh
python3 frontends/torch/export.py --model resnet18 --out /tmp/r18
python3 frontends/common/emit_driver.py /tmp/r18/resnet18.mlir -o /tmp/r18/driver.c
bash tests/tools/build_and_run_mpi.sh /tmp/r18/resnet18.mlir --driver /tmp/r18/driver.c --np 4 -- /tmp/r18/resnet18

python3 frontends/common/conformance.py --models mlp,resnet18,transformer_block --np 4,8 --work /tmp/conf --report results.md
```

`export.py` always writes linalg on tensors, torch-mlir's `linalg-on-tensors` output type: the DHIR pipeline takes
no other one.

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
  `~/.cache/dhir-models`, as the tier-3 tests do), compiled once per rank count with the PMPI profiler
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
  flags. Runs where the batch is smaller than the rank count (ResNet-18: batch 5;
  transformer block: batch 2) are marked, since some ranks then sit idle.
- Kernels are compiled with `-O2`, or the flags in `DHIR_KERNEL_OPT` or `--kernel-opt=FLAGS` (e.g.
  `--kernel-opt=-O0`).
- `OMP_WAIT_POLICY` is chosen per run, unless it is set: `active` when ranks x threads fit the hardware threads
  bench.py may use, so that a small loop does not wait for sleeping threads to wake up, and `passive` when they do
  not, since spinning threads would then take the CPUs other ranks need. The summary has it for each run.
- `DHIR_TASK_PARALLEL_MIN_WORK=N`, if set, compiles with `--task-parallel-min-work=N`, the least work of a loop nest that
  runs on several threads; the summary has it. Run bench.py once per value (each with its own `--out`) to compare several.
- `DHIR_DISTRIBUTE_MIN_WORK=N`, if set, compiles with `--distribute-min-work=N`, the work that takes as long as one message
  between the ranks: an op is split if that saves more than its messages cost (0: every op that can be). The summary has it.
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

For an ONNX file that does not come from `torch/models.py`, `onnx/import_onnx.py model.onnx --name
NAME -o NAME.mlir` writes the module only; the `.bin` inputs and golden outputs come from whatever
ran the model. The import upgrades a model below opset 20 (`--opset`) and needs static input shapes.

## Model status

| Model | Status |
|-------|--------|
| `mlp` | passes; tier 2 (`mlp.test` at 4 ranks, `tests/python/conformance.test` at 8) |
| `argmax_head` | passes; tier 2 (`argmax_head.test`, 4 ranks): `mlp`, then `torch.argmax(logits, dim=1)`, an int64 output |
| `max_dim` | passes; tier 2 (`max_dim.test`, 4 ranks): `torch.max(x, dim=1)`, values and int64 indices |
| `resnet18` | passes; tier 3 (`resnet18.test`, 4 ranks) |
| `transformer_block` | passes; tier 3 (`transformer_block.test`, 4 ranks) |
| the models of tier 4 | outcomes, timings and known limits in `tests/linalg/README.md` |
