# The ML models on a GPU: numbers from Colab's Tesla T4 and Kaggle's two T4s

What the GPU path of the linalg pipeline does on a real GPU: mlp, resnet18 and transformer_block, compiled by
`dhir-opt` from their torch-mlir exports, run on the free Tesla T4 that Google Colab provides and on a Kaggle notebook
with two T4s, next to the same models on the same VM's CPU. Anyone can rerun them: `tools/colab/make_bundle.sh`, then
the steps in `tools/colab/COLAB.md` (Colab or Kaggle).

These historical timings predate the shared planner’s reuse of exact tiles between adjacent launches.
The tables name the settings of `DHIR_GPU_RESIDENCY`, which says what stays on the GPU between tasks: nothing (`none`,
the default), the weights (`weights`), or the weights and, for the rest of a call, the tasks' buffers (`all`). See the
main README.

## Setup

| | Colab | Kaggle |
|---|---|---|
| Date | 2026-12-26, 07:16 UTC | 2026-12-26, 07:16 UTC |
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
| node2 | `system_config_1_node_2_gpus.json` | 2 ranks on one node with two GPUs, each on its own; Kaggle only |
| hetero | `system_config_3_hetero.json` | 1 GPU rank (GPU 0) + 2 CPU ranks, one MPMD launch |
| cpu1 | `system_config_1_cpu.json` | 1 CPU rank (GPU hidden) |
| cpu3 | `system_config_3_cpu.json` | 3 CPU ranks (GPU hidden) |

Each rank has its share of the vCPUs as OpenMP threads, at least one: with 3 ranks that is 1 on both hosts, and with
1 rank 2 on Colab and 4 on Kaggle.

resnet18 has 5 images of 64x64 and transformer_block a batch of 2 x 16 tokens. resnet18_224_b32 is resnet18 on 32
images of 224x224: enough work for two GPUs.

The times come from two of the kit's checks. Both make 1 warm-up call after the first call, and "per call" is the
slowest rank's mean over the timed calls:

- **Check (g)**, for the GPU configs: 3 runs of 20 timed calls without the profiler, of which the tables give the
  median. The settings take turns.
- **Check (d)**, for the CPU configs and the profiles: one run of 5 timed calls with the profiler. On the GPU configs,
  with `all`.

## Correctness

Every model matches PyTorch on every config and with every setting, in the first call and in one after the timed ones,
with the same largest absolute differences on Colab and Kaggle:

| Model | gpu1, gpu2, node2, hetero | cpu1, cpu3 |
|---|---|---|
| mlp | 5.96e-08 | 5.96e-08 |
| resnet18 | 3.81e-06 | 3.81e-06 |
| transformer_block | 4.77e-07 | 3.28e-07 |
| resnet18_224_b32 (not on hetero) | 3.16e-06 | not run |

The small kernels (matmul, conv2d, pool2d, matmul+relu, row argmax, exp, erf, and two on data residency and copies) also
pass on gpu1, gpu2, node2 and hetero against their C references, and compute-sanitizer memcheck finds no errors or
leaks in `matmul_odd`. All 71 checks pass on Kaggle, and on Colab 55, all but the 16 that need two GPUs.

## Time per call

Per-call time in ms:

| Model | Host | `DHIR_GPU_RESIDENCY` | gpu1 | gpu2 | node2 | hetero | cpu1 | cpu3 |
|---|---|---|---|---|---|---|---|---|
| mlp | Colab | none | 0.618 | 1.64 | | 0.879 | 0.0014 | 0.028 |
| | | weights | 0.085 | 0.898 | | 0.116 | | |
| | | all | 0.049 | 0.466 | | 0.084 | | |
| | Kaggle | none | 0.839 | 1.32 | 1.33 | 1.41 | 0.0009 | 0.058 |
| | | weights | 0.083 | 0.106 | 0.104 | 0.134 | | |
| | | all | 0.053 | 0.059 | 0.056 | 0.082 | | |
| resnet18 | Colab | none | 43.2 | 63.4 | | 537 | 573 | 805 |
| | | weights | 25.1 | 27.3 | | 490 | | |
| | | all | 8.72 | 11.4 | | 431 | | |
| | Kaggle | none | 48.7 | 49.1 | 46.2 | 557 | 535 | 518 |
| | | weights | 28.8 | 17.6 | 21.2 | 519 | | |
| | | all | 9.79 | 6.53 | 7.62 | 509 | | |
| transformer_block | Colab | none | 7.55 | 9.27 | | 10.9 | 1.61 | 2.42 |
| | | weights | 1.76 | 1.62 | | 2.53 | | |
| | | all | 0.682 | 1.28 | | 2.60 | | |
| | Kaggle | none | 10.4 | 10.1 | 10.2 | 14.5 | 1.78 | 1.39 |
| | | weights | 1.85 | 1.70 | 1.94 | 2.08 | | |
| | | all | 0.702 | 0.806 | 0.843 | 1.67 | | |
| resnet18_224_b32 | Colab | all | 548 | 639 | | | | |
| | Kaggle | all | 569 | 294 | 286 | | | |

- **Two GPUs** (gpu2 and node2 on Kaggle) with `all` are 1.94x and 1.99x as fast as one for resnet18_224_b32. The small
  resnet18 gains less, 1.50x on gpu2 and 1.28x on node2. With `none`, it gains nothing clear. mlp and transformer_block
  gain nothing with `all`: they have too little work, and transformer_block, which runs on one of the two GPUs, still
  sends its result to the other rank.
- **gpu2 on Colab** is slower than gpu1 in all but one row, as its two ranks compete for the one T4 (and, with MPI, for
  the 2 vCPUs): it is a check that two GPU ranks work, not a scaling result.
- **resnet18** on one GPU of Kaggle is 11x as fast as on one CPU rank with `none`, and 55x with `all`.
- **transformer_block** is faster on the GPU than on one CPU rank only with `all` (2.4x on Colab, 2.5x on Kaggle). With
  `weights`, the CPU is a little faster, and with `none` about 5x on Colab and 6x on Kaggle: a call is 45 small kernels,
  and copies and allocations take most of its time.
- **mlp** is too small for the GPU: a call takes one CPU rank about 1 µs, and the GPU 49 µs at best.
- **hetero** is held back by its CPU ranks: the GPU rank finishes its share and waits for theirs. So for resnet18 the
  setting makes little difference, and it is far slower than gpu1.
- **cpu3** gains little over cpu1, whose one rank has about as many threads as cpu3's three together: at most 1.3x, for
  transformer_block on Kaggle. On Colab, it is slower for every model.
- **The first call** also includes one-time setup, on a GPU rank mostly the CUDA context and the driver compiling the
  PTX. For resnet18 on gpu1 it takes 881 ms (Colab) and 917 ms (Kaggle) in the first run on the VM, and 251 and 287 ms
  in later runs with `all`, probably because the driver caches what it has compiled.

## Where the GPU rank's time goes

From the profiler, over 5 timed calls with `all`, for rank 0. The profiler waits for the GPU before and after each copy,
so the copies are timed alone, and GPU sync is mostly the time of the kernels:

| Model, config | Host | Copies | Copies (ms) | GPU sync (ms) | MPI (ms) | Rank's wall time (ms) |
|---|---|---|---|---|---|---|
| resnet18, gpu1 | Colab | 195 | 2.7 | 45.8 | 0.0 | 53.5 |
| | Kaggle | 195 | 2.2 | 41.5 | 0.0 | 47.3 |
| resnet18, gpu2 | Colab | 190 | 19.2 | 58.6 | 23.7 | 106.7 |
| | Kaggle | 190 | 2.2 | 57.6 | 0.1 | 63.2 |
| resnet18, node2 | Kaggle | 190 | 2.2 | 53.5 | 0.1 | 59.6 |
| resnet18, hetero | Colab | 190 | 4.7 | 81.3 | 2121.7 | 2215.6 |
| | Kaggle | 190 | 2.6 | 47.4 | 2862.7 | 2919.1 |
| transformer_block, gpu1 | Colab | 60 | 1.6 | 1.1 | 0.0 | 4.1 |
| | Kaggle | 60 | 1.9 | 1.3 | 0.0 | 4.6 |
| transformer_block, gpu2 | Colab | 75 | 4.8 | 4.5 | 8.6 | 21.0 |
| | Kaggle | 75 | 1.8 | 1.8 | 0.1 | 5.2 |
| transformer_block, node2 | Kaggle | 75 | 2.0 | 2.0 | 0.1 | 5.6 |
| transformer_block, hetero | Colab | 150 | 2.4 | 1.8 | 6.5 | 12.9 |
| | Kaggle | 150 | 2.1 | 1.9 | 4.3 | 9.8 |

- **resnet18** spends most of its time in kernels. On two GPUs, a rank has 3 or 2 of the 5 images, but its kernels do not
  take less time in these profiled runs, although a call without the profiler is faster than on one GPU. Why is not
  known.
- **Sharing one T4 between two ranks** (gpu2 on Colab) makes each rank's copies wait behind the other's kernels:
  resnet18's take about 9 times as long as with a T4 per rank.

## What is copied

What one call copies, allocates and launches on the GPU rank (rank 0), after the first call, which with `weights` and
`all` also copies the weights and allocates. Counted under the mock GPU runtime, with the configs above:

| Model, config | | Copies to the GPU | Copies back | Device allocations | Kernels |
|---|---|---|---|---|---|
| mlp, gpu1 | none | 10 | 4 | 12 | 4 |
| | weights | 6 | 4 | 0 | 4 |
| | all | 1 | 1 | 0 | 4 |
| resnet18, gpu1 | none | 175, 62.92 MB | 41, 8.17 MB | 193 | 41 |
| | weights | 93, 16.14 MB | 41, 8.17 MB | 0 | 41 |
| | all | 22, 0.31 MB | 1, 0.02 MB | 0 | 58 |
| resnet18, gpu2 | none | 175, 56.47 MB | 41, 4.90 MB | 193 | 41 |
| | weights | 93, 9.69 MB | 41, 4.90 MB | 0 | 41 |
| | all | 22, 0.20 MB | 1, 0.01 MB | 0 | 58 |
| resnet18, hetero | none | 175, 53.25 MB | 41, 3.27 MB | 193 | 41 |
| | weights | 93, 6.47 MB | 41, 3.27 MB | 0 | 41 |
| | all | 22, 0.14 MB | 1, 0.01 MB | 0 | 58 |
| transformer_block, gpu1 | none | 86, 1.54 MB | 45, 0.39 MB | 116 | 45 |
| | weights | 74, 1.37 MB | 45, 0.39 MB | 0 | 45 |
| | all | 7, 0.79 MB | 1, 0.01 MB | 0 | 45 |
| transformer_block, gpu2 | none | 85, 1.52 MB | 44, 0.36 MB | 110 | 44 |
| | weights | 73, 1.34 MB | 44, 0.36 MB | 0 | 44 |
| | all | 10, 0.81 MB | 2, 0.03 MB | 0 | 44 |
| transformer_block, hetero | none | 79, 0.69 MB | 38, 0.13 MB | 102 | 38 |
| | weights | 67, 0.51 MB | 38, 0.13 MB | 0 | 38 |
| | all | 16, 0.32 MB | 11, 0.07 MB | 0 | 38 |

- **The weights** are 47 MB of what resnet18 copies to the GPU with `none`.
- **What resnet18 still copies to the GPU** with `all` is its input and small buffers that the host computes on every
  call, such as the scales of the batch norms. What it copies back are its rows of the result.
- **Some copies are made on the GPU:** with `all`, resnet18 makes 16 on gpu1 and 15 on gpu2 and hetero, and
  transformer_block 4 on gpu1 and 3 on gpu2 and hetero. This table leaves them out, but the profiles above count them.
  resnet18 launches 17 more kernels, as copies of what a task wrote into the zeros around it are kernels too. The GPU
  also fills 25 buffers with one value, such as these zeros.
- **On gpu2, transformer_block runs on one GPU:** its ops are too small to pay for messages between two.
- **The host waits for the GPU** once per kernel in a resnet18 call on gpu1 with `none` and `weights`, and once per call
  with `all`.
- **Memory:** resnet18's data takes at most 58 MB of the GPU's on gpu1 with `all`, of which 47 MB are the weights, and
  10 MB with `none`. With `all`, a buffer takes its whole size on every GPU that uses a part of it.

## Caveats

- Colab's and Kaggle's vCPUs are shared, and times vary: resnet18 on Colab's cpu3 took 546 to 1130 ms a call within one
  run, and with `none` on Colab's gpu2 54 to 76 ms in its three runs.
- The Colab VM has 2 vCPUs, so the 3-rank configs (hetero, cpu3) are oversubscribed there: they show that the
  configurations work, not how they scale.
- Colab has one GPU, so its gpu2 ranks share it. On Kaggle each gpu2 rank is launched with its own T4
  (`CUDA_VISIBLE_DEVICES=0` and `=1`; the report header says "a GPU per rank"), and node2's ranks see both and take one
  each. Two GPUs are the most that was measured, and never on two machines.
- The hardware and driver can change between sessions. The report header of each run records what it ran on.

## Reproducing

```sh
tools/colab/make_bundle.sh        # here: build/colab/dhir-bundle-<sha>.tar.gz
```

Then follow `tools/colab/COLAB.md`, on Colab or Kaggle: upload the bundle, run `setup.sh` (about 5 minutes on a
fresh Colab runtime), then `run_gpu_checks.sh` (roughly 20 to 30 minutes). The report's last sections are the times of
check (g) and the profiler table of every run of check (d).
