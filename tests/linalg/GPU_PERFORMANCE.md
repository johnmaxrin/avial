# The ML models on a GPU: numbers from Colab's Tesla T4 and Kaggle's two T4s

What the GPU path of the linalg pipeline does on a real GPU: mlp, resnet18 and transformer_block, compiled by
`dhir-opt` from their torch-mlir exports, run on the free Tesla T4 that Google Colab provides and on a Kaggle notebook
with two T4s, next to the same models on the same VM's CPU. Anyone can rerun them: `tools/colab/make_bundle.sh`, then
the steps in `tools/colab/COLAB.md` (Colab or Kaggle).

The tables name the settings of `DHIR_GPU_RESIDENCY`, which says what stays on the GPU between tasks: nothing (`none`,
the default), the weights (`weights`), or the weights and, for the rest of a call, the tasks' buffers (`all`). See the
main README.

## Setup

| | Colab | Kaggle |
|---|---|---|
| Date | 2026-12-25, 10:09 UTC | 2026-12-25, 10:02 UTC |
| GPU | Tesla T4 (sm_75, 15 GB), driver 580.82.07, CUDA 13.0 | **2x** Tesla T4 (sm_75, 15 GB), driver 580.178.04, CUDA 13.0 |
| Host | Colab VM, Ubuntu 24.04, **2 vCPUs**, 12 GB | Kaggle notebook ("GPU T4 x2"), Ubuntu 24.04, **4 vCPUs**, 31 GB |

Both ran the same code, with dhir-opt's default options, LLVM/MLIR 23.1.8 (apt.llvm.org), Open MPI 4.1.6, kernels
embedded as PTX (JIT-compiled by the driver at load) and CPU code compiled with `-O2`. Harness:
`tools/colab/gpu_checks.py`.

Configs (`tests/configs/`; they are written for the cluster's sm_61 GPUs, and the kit retargeted them to the T4's
sm_75, as `setup.sh` arranges through `DHIR_GPU_ARCH`):

| Name | Config | Ranks |
|---|---|---|
| gpu1 | `system_config_1_gpu.json` | 1 rank on a GPU node |
| gpu2 | `system_config_2_gpu.json` | 2 ranks on GPU nodes: on Colab **sharing the one T4**, on Kaggle **a T4 each** |
| hetero | `system_config_3_hetero.json` | 1 GPU rank (GPU 0) + 2 CPU ranks, one MPMD launch |
| cpu1 | `system_config_1_cpu.json` | 1 CPU rank (GPU hidden) |
| cpu3 | `system_config_3_cpu.json` | 3 CPU ranks (GPU hidden) |

The times come from two of the kit's checks. Both make 1 warm-up call after the first call, and "per call" is the
slowest rank's mean over the timed calls:

- **Check (g)**, for the GPU configs: 3 runs of 20 timed calls without the profiler, of which the tables give the
  median. The settings take turns.
- **Check (d)**, for the CPU configs and the profiles: one run of 5 timed calls with the profiler. On the GPU configs,
  with `all`.

## Correctness

Every model matches PyTorch on every config and with every setting, in the first call and in one after the timed ones,
with the same largest absolute differences on Colab and Kaggle:

| Model | gpu1, gpu2, hetero | cpu1, cpu3 |
|---|---|---|
| mlp | 5.96e-08 | 5.96e-08 |
| resnet18 | 3.81e-06 | 3.81e-06 |
| transformer_block | 4.77e-07 | 3.28e-07 |

The small kernels (matmul, conv2d, pool2d, matmul+relu, row argmax, exp, erf) also pass on gpu1, gpu2 and hetero
against their C references, and compute-sanitizer memcheck finds no errors or leaks in `matmul_odd`: 50 of 50 checks
on both.

## Time per call

Per-call time in ms:

| Model | Host | `DHIR_GPU_RESIDENCY` | gpu1 | gpu2 | hetero | cpu1 | cpu3 |
|---|---|---|---|---|---|---|---|
| mlp | Colab | none | 0.617 | 1.75 | 0.851 | 0.0011 | 0.055 |
| | | weights | 0.101 | 0.884 | 0.219 | | |
| | | all | 0.049 | 0.459 | 0.070 | | |
| | Kaggle | none | 0.791 | 1.22 | 1.40 | 0.0012 | 0.063 |
| | | weights | 0.096 | 0.104 | 0.127 | | |
| | | all | 0.049 | 0.055 | 0.062 | | |
| resnet18 | Colab | none | 43.6 | 60.8 | 489 | 526 | 646 |
| | | weights | 28.7 | 34.3 | 461 | | |
| | | all | 14.3 | 27.8 | 482 | | |
| | Kaggle | none | 48.1 | 49.3 | 256 | 501 | 320 |
| | | weights | 25.6 | 22.9 | 243 | | |
| | | all | 16.3 | 22.1 | 245 | | |
| transformer_block | Colab | none | 7.79 | 16.0 | 11.3 | 1.38 | 3.54 |
| | | weights | 1.65 | 10.2 | 3.86 | | |
| | | all | 0.637 | 3.37 | 2.52 | | |
| | Kaggle | none | 9.77 | 13.8 | 12.0 | 1.49 | 3.76 |
| | | weights | 1.55 | 1.80 | 4.13 | | |
| | | all | 0.633 | 0.938 | 3.41 | | |

- **resnet18:** one GPU is 12x (Colab) and 10x (Kaggle) faster than one CPU rank with `none`, and 37x and 31x with
  `all`.
- **transformer_block** is faster on the GPU than on one CPU rank only with `all`, by 2.2x and 2.4x. With `none`, the
  CPU is 5.6x and 6.6x faster: a call is 45 small kernels, and copies and allocations take most of its time.
- **mlp** is too small for the GPU: a call takes one CPU rank about 1 µs, and the GPU 49 µs at best.
- **gpu2** is slower than gpu1, except for resnet18 on Kaggle with `weights` (22.9 against 25.6 ms). On Colab its two
  ranks compete for the one T4 (and, with MPI, for the 2 vCPUs): it is a check that two GPU ranks work, not a scaling
  result. With a T4 per rank (Kaggle) and `all`, it is 1.4x slower for resnet18 and 1.5x for transformer_block.
- **hetero** is held back by its CPU ranks: the GPU rank finishes its share and waits for theirs. So for resnet18 the
  setting makes no clear difference. It is faster there than cpu3 on both hosts, but far slower than gpu1.
- **cpu3** gains only on resnet18 on Kaggle, where there is a vCPU per rank: 1.6x faster than cpu1. The other two models
  are too small to split.
- **The first call** also includes one-time setup, on a GPU rank mostly the CUDA context and the driver compiling the
  PTX. For resnet18 on gpu1 it takes 917 ms (Colab) and 960 ms (Kaggle) in the first run on the VM, and 269 and 287 ms
  in later runs, probably because the driver caches what it has compiled.

## Where the GPU rank's time goes

From the profiler, over 5 timed calls with `all`, for rank 0. The profiler waits for the GPU before and after each copy,
so the copies are timed alone, and GPU sync is mostly the time of the kernels:

| Model, config | Host | Copies | Copies (ms) | GPU sync (ms) | MPI (ms) | Rank's wall time (ms) |
|---|---|---|---|---|---|---|
| resnet18, gpu1 | Colab | 320 | 17.6 | 40.2 | 0.0 | 64.2 |
| | Kaggle | 320 | 17.6 | 62.0 | 0.0 | 85.9 |
| resnet18, gpu2 | Colab | 400 | 51.8 | 63.4 | 1.0 | 173.2 |
| | Kaggle | 400 | 16.9 | 52.4 | 0.2 | 101.1 |
| resnet18, hetero | Colab | 400 | 30.5 | 91.6 | 1748.1 | 2004.0 |
| | Kaggle | 400 | 14.3 | 55.5 | 965.2 | 1153.7 |
| transformer_block, gpu1 | Colab | 95 | 2.0 | 1.3 | 0.0 | 4.6 |
| | Kaggle | 95 | 2.2 | 2.0 | 0.0 | 5.6 |
| transformer_block, gpu2 | Colab | 140 | 29.4 | 38.1 | 2.6 | 72.6 |
| | Kaggle | 140 | 2.0 | 2.3 | 0.2 | 6.0 |
| transformer_block, hetero | Colab | 185 | 2.6 | 1.9 | 30.5 | 36.9 |
| | Kaggle | 185 | 2.5 | 1.9 | 12.6 | 18.8 |

- **resnet18 on gpu1** spends most of its time in kernels.
- **Sharing one T4 between two ranks** (gpu2 on Colab) makes each rank's copies and kernels wait behind the other's:
  transformer_block's take over 10 times as long as with a T4 per rank.

## What is copied

What one call copies, allocates and launches on the GPU rank (rank 0), after the first call, which with `weights` and
`all` also copies the weights and allocates. Counted under the mock GPU runtime, with the configs above:

| Model, config | | Copies to the GPU | Copies back | Device allocations | Kernels |
|---|---|---|---|---|---|
| mlp, gpu1 | none | 10 | 4 | 12 | 4 |
| | weights | 6 | 4 | 0 | 4 |
| | all | 3 | 1 | 0 | 4 |
| resnet18, gpu1 | none | 175, 62.92 MB | 41, 8.17 MB | 193 | 41 |
| | weights | 93, 16.14 MB | 41, 8.17 MB | 0 | 41 |
| | all | 62, 10.53 MB | 1, 0.02 MB | 0 | 58 |
| resnet18, gpu2 | none | 175, 56.47 MB | 41, 4.90 MB | 193 | 41 |
| | weights | 93, 9.69 MB | 41, 4.90 MB | 0 | 41 |
| | all | 62, 6.33 MB | 18, 2.45 MB | 0 | 41 |
| resnet18, hetero | none | 175, 53.25 MB | 41, 3.27 MB | 193 | 41 |
| | weights | 93, 6.47 MB | 41, 3.27 MB | 0 | 41 |
| | all | 62, 4.22 MB | 18, 1.63 MB | 0 | 41 |
| transformer_block, gpu1 | none | 86, 1.54 MB | 45, 0.39 MB | 116 | 45 |
| | weights | 74, 1.37 MB | 45, 0.39 MB | 0 | 45 |
| | all | 17, 0.88 MB | 1, 0.01 MB | 0 | 45 |
| transformer_block, gpu2 | none | 85, 0.85 MB | 44, 0.18 MB | 114 | 44 |
| | weights | 73, 0.67 MB | 44, 0.18 MB | 0 | 44 |
| | all | 23, 0.46 MB | 5, 0.03 MB | 0 | 44 |
| transformer_block, hetero | none | 79, 0.69 MB | 38, 0.13 MB | 102 | 38 |
| | weights | 67, 0.51 MB | 38, 0.13 MB | 0 | 38 |
| | all | 26, 0.36 MB | 11, 0.07 MB | 0 | 38 |

- **The weights** are 47 MB of what resnet18 copies to the GPU with `none`.
- **What resnet18 still copies to the GPU** with `all` is what the host writes on every call: its input, and buffers
  that host loops fill with zeros. What it copies back on gpu2 and hetero, it sends to other nodes, except its own rows
  of the result.
- **Some copies are made on the GPU:** with `all`, each model makes one on gpu1, which the table leaves out but the
  profiles count, and resnet18 launches 17 more kernels there, as copies of what a task wrote into the zeros around it
  are kernels too.
- **The host waits for the GPU** once per kernel in a resnet18 call on gpu1 with `none` and `weights`, and once per call
  with `all`.
- **Memory:** resnet18's data takes at most 53 MB of the GPU's on gpu1 with `all`, of which 47 MB are the weights, and
  10 MB with `none`. With `all`, a buffer takes its whole size on every GPU that uses a part of it.

## Caveats

- Colab's and Kaggle's vCPUs are shared, and times vary: resnet18 with `all` on Colab's gpu2 took 27 to 47 ms a call in
  its three runs, and with `none` on hetero 419 to 504 ms.
- The Colab VM has 2 vCPUs, so the 3-rank configs (hetero, cpu3) are oversubscribed there: they show that the
  configurations work, not how they scale. Kaggle's 4 vCPUs fit them.
- The kit does not set `OMP_NUM_THREADS`, so each rank, cpu1's too, starts OpenMP's default number of threads: up to one
  per vCPU, also when several ranks share the vCPUs.
- Colab has one GPU, so its gpu2 ranks share it. On Kaggle each gpu2 rank is launched with its own T4
  (`CUDA_VISIBLE_DEVICES=0` and `=1`; the report header says "a GPU per rank"), but the profiler does not record the
  device. gpu2 splits one model over two ranks: it is still no multi-GPU scaling study.
- The hardware and driver can change between sessions. The report header of each run records what it ran on.

## Reproducing

```sh
tools/colab/make_bundle.sh        # here: build/colab/dhir-bundle-<sha>.tar.gz
```

Then follow `tools/colab/COLAB.md`, on Colab or Kaggle: upload the bundle, run `setup.sh` (about 5 minutes on a
fresh Colab runtime), then `run_gpu_checks.sh` (about 15 minutes). The report's last sections are the times of check (g)
and the profiler table of every run of check (d).
