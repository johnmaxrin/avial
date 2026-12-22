# The ML models on a GPU: numbers from Colab's Tesla T4 and Kaggle's two T4s

What the GPU path of the linalg pipeline does on a real GPU: mlp, resnet18 and transformer_block, compiled by
`dhir-opt` from their torch-mlir exports, run on the free Tesla T4 that Google Colab provides and on a Kaggle notebook
with two T4s, next to the same models on the same VM's CPU. Anyone can rerun them: `tools/colab/make_bundle.sh`, then
the steps in `tools/colab/COLAB.md` (Colab or Kaggle).

## Setup

| | Colab | Kaggle |
|---|---|---|
| Date | 2026-12-22, 18:29 UTC | 2026-12-22, 18:32 UTC |
| GPU | Tesla T4 (sm_75, 15 GB), driver 580.82.07, CUDA 13.0 | **2x** Tesla T4 (sm_75, 15 GB), driver 580.178.04, CUDA 13.0 |
| Host | Colab VM, Ubuntu 24.04, **2 vCPUs**, 12 GB | Kaggle notebook ("GPU T4 x2"), Ubuntu 24.04, **4 vCPUs**, 31 GB |

Both ran the same code, the first with collective communication and direct GPU copies in dhir-to-mpi, with LLVM/MLIR
23.1.8 (apt.llvm.org), Open MPI 4.1.6, kernels embedded as PTX (JIT-compiled by the driver at load) and CPU code
compiled with `-O2`. Harness: `tools/colab/gpu_checks.py`, check (d)/(f): a driver from
`emit_driver.py --bench 5 --warmup 1`, linked with the profiler. Runs of older code are under
[Compared with the earlier runs](#compared-with-the-earlier-runs).

Configs (`tests/configs/`; they are written for the cluster's sm_61 GPUs, and the kit retargeted them to the T4's
sm_75, as `setup.sh` arranges through `DHIR_GPU_ARCH`):

| Name | Config | Ranks |
|---|---|---|
| gpu1 | `system_config_1_gpu.json` | 1 rank on a GPU node |
| gpu2 | `system_config_2_gpu.json` | 2 ranks on GPU nodes: on Colab **sharing the one T4**, on Kaggle **a T4 each** |
| hetero | `system_config_3_hetero.json` | 1 GPU rank (GPU 0) + 2 CPU ranks, one MPMD launch |
| cpu1 | `system_config_1_cpu.json` | 1 CPU rank (GPU hidden) |
| cpu3 | `system_config_3_cpu.json` | 3 CPU ranks (GPU hidden) |

Each run checks the first call against PyTorch, makes 1 warm-up call, then times 5 calls. "Per call" is the slowest
rank's mean over those 5. The first call also includes one-time setup: on a GPU rank that is mostly the CUDA context
and the driver compiling the PTX.

## Correctness

Every run matches PyTorch, with the same largest absolute difference on Colab and Kaggle:

| Model | gpu1, gpu2 | hetero | cpu1, cpu3 |
|---|---|---|---|
| mlp | 5.96e-08 | 5.96e-08 | 5.96e-08 |
| resnet18 | 3.34e-06 | 2.62e-06 | 3.81e-06 |
| transformer_block | 4.77e-07 | 4.77e-07 | 3.28e-07 |

The small kernels (matmul, conv2d, pool2d, matmul+relu, row argmax, exp, erf) also pass on gpu1, gpu2 and hetero
against their C references, and compute-sanitizer memcheck finds no errors or leaks in `matmul_odd`: 38 of 38 checks
on both.

## Time per call

Per-call time in ms:

| Model | Host | gpu1 | gpu2 | hetero | cpu1 | cpu3 |
|---|---|---|---|---|---|---|
| mlp | Colab | 0.91 | 5.95 | 1.35 | 0.014 | 0.30 |
| | Kaggle | 1.22 | 1.95 | 2.13 | 0.012 | 1.50 |
| resnet18 | Colab | 82.2 | 169.6 | 539.7 | 674.2 | 787.6 |
| | Kaggle | 88.1 | 104.8 | 342.8 | 528.4 | 411.6 |
| transformer_block | Colab | 13.0 | 58.0 | 25.8 | 2.0 | 43.5 |
| | Kaggle | 16.1 | 23.6 | 28.6 | 2.1 | 11.7 |

First call, in ms, gpu1 and cpu1: mlp 345 and 9 (Colab), 413 and 8 (Kaggle); resnet18 1094 and 1114, 1217 and 555;
transformer_block 760 and 13, 804 and 10.

- **resnet18:** one GPU is 6.0x faster per call than one CPU rank on Kaggle and 8.2x on Colab. Colab's CPU time is
  unsteady (512 to 952 ms over the 5 calls), so Kaggle's ratio is the better one (521 to 533 ms).
- **transformer_block:** the CPU is faster, by 6.5x (Colab) and 7.5x (Kaggle). A call is 65 small kernels.
- **mlp:** too small for the GPU. A call is 5 small kernels, and copies and launches cost 67x (Colab) and 98x (Kaggle)
  the CPU's 12–14 µs.
- **gpu2** is slower than gpu1 for every model. On Colab its two ranks compete for the one T4 (and, with MPI, for the 2
  vCPUs): it is a check that two GPU ranks work, not a scaling result.
  - With a T4 per rank and 4 vCPUs (Kaggle), gpu2 is 1.6x (resnet18) and 2.5x (transformer_block) faster than on
    Colab, but still 1.2x and 1.5x slower than gpu1. The run does not separate what the second GPU gave from what the
    extra vCPUs gave.
  - Each resnet18 rank of gpu2 makes the same 2170 copies as gpu1's one rank, so splitting the work does not split the
    copies; and its rank 0 sends 67 MB and receives 51 MB over the 5 timed calls.
- **cpu3** gains only on resnet18 on Kaggle, where there is a vCPU per rank: 1.3x faster than cpu1. The other two
  models are too small to split: transformer_block is 5.5x slower on 3 ranks there, and 22x slower on Colab, where the
  3-rank configs are oversubscribed.
- **hetero** is held back by its CPU ranks. The GPU rank finishes its share and waits for theirs: resnet18's GPU rank
  spends 2.07 of its 2.69 s in MPI on Colab, 1.13 of 1.71 s on Kaggle. For resnet18 it still beats cpu1 and cpu3 on
  both hosts.

## Where a GPU rank's time goes

From the profiler, over the 5 timed calls, for the GPU rank (rank 0; rank 1 of gpu2 on its own row where each has its
own T4). **Copy time includes the kernels.** A task's copy back follows its kernel's launch on the same stream, and the
profiler times each copy until the stream is synchronized, so that copy also waits for the kernel. GPU sync is the time
in the generated code's own `mgpuStreamSynchronize` calls, which then have almost nothing left to wait for. The
profiler cannot tell copies and kernels apart.

Colab (gpu2's ranks share the T4):

| Model, config | Copies | Copy and kernel time (ms) | GPU sync (ms) | MPI (ms) | Rank's wall time (ms) | Copies' and kernels' share |
|---|---|---|---|---|---|---|
| mlp, gpu1 | 80 | 0.9 | 0.03 | 0.0 | 4.6 | 19% |
| mlp, gpu2 | 80 | 20.8 | 0.06 | 2.1 | 29.7 | 70% |
| resnet18, gpu1 | 2170 | 227.9 | 1.0 | 0.0 | 410.8 | 55% |
| resnet18, gpu2 | 2170 | 459.3 | 1.7 | 86.8 | 848.2 | 54% |
| resnet18, hetero | 2170 | 256.8 | 1.4 | 2074.8 | 2694.2 | 10% |
| transformer_block, gpu1 | 880 | 16.8 | 0.5 | 0.0 | 65.0 | 26% |
| transformer_block, gpu2 | 880 | 176.8 | 0.9 | 27.7 | 289.8 | 61% |

Kaggle (a T4 per rank):

| Model, config | Copies | Copy and kernel time (ms) | GPU sync (ms) | MPI (ms) | Rank's wall time (ms) | Copies' and kernels' share |
|---|---|---|---|---|---|---|
| mlp, gpu1 | 80 | 0.9 | 0.03 | 0.0 | 6.1 | 15% |
| mlp, gpu2 | 80 | 0.9 | 0.07 | 0.6 | 9.8 | 10% |
| resnet18, gpu1 | 2170 | 202.9 | 0.9 | 0.0 | 440.4 | 46% |
| resnet18, gpu2 | 2170 | 191.3 | 1.3 | 28.3 | 524.0 | 37% |
| resnet18, gpu2 rank 1 | 2170 | 169.3 | 1.1 | 55.9 | 524.0 | 32% |
| resnet18, hetero | 2170 | 208.9 | 1.4 | 1130.6 | 1714.0 | 12% |
| transformer_block, gpu1 | 880 | 16.0 | 0.5 | 0.0 | 80.6 | 20% |
| transformer_block, gpu2 | 880 | 14.7 | 0.6 | 5.6 | 117.8 | 12% |
| transformer_block, gpu2 rank 1 | 810 | 14.1 | 0.5 | 14.9 | 117.8 | 12% |

- **Copies and kernels are about half of resnet18's time on gpu1.** Each GPU task copies its inputs, weights included,
  to the GPU on every call, and its outputs back; weights are not kept on the device.
  - A resnet18 call on gpu1 makes 434 copies: 80 MB to the device, of which the weights are about 47 MB (11.7 M float
    parameters), and 26 MB back (counted in the generated code).
  - That is 106 MB in 46 ms (Colab) and 41 ms (Kaggle), kernels included, so the copies run at 2.3 and 2.6 GB/s or
    more. They are from and to pageable host memory.
- **The rest of a GPU rank's time is host-side work.** For resnet18 on gpu1, what copies, kernels and sync leave is
  36 ms a call on Colab and 47 ms on Kaggle. This time was not broken down further. It includes:
  - allocating and freeing device buffers on every call (411 of each);
  - loading and unloading a GPU module and creating and destroying a stream for each of the 150 kernels;
  - the code every rank runs outside tasks.
- **Sharing one T4 between two ranks (gpu2) doubles resnet18's copy and kernel time,** and takes transformer_block's to
  10x, because each rank's work waits behind the other's. With a T4 per rank (Kaggle), each gpu2 rank's is about
  gpu1's or less (resnet18: 191 and 169 ms against 203 ms), which supports this.

## Compared with the earlier runs

Per-call time in ms, earlier runs → these:

| Model | Host | gpu1 | gpu2 | hetero | cpu1 | cpu3 |
|---|---|---|---|---|---|---|
| mlp | Colab | 1.06–1.89 → 0.91 | 6.56–7.70 → 5.95 | 2.17–2.19 → 1.35 | 0.021–0.026 → 0.014 | 1.14–1.15 → 0.30 |
| | Kaggle | 1.40 → 1.22 | 3.01 → 1.95 | 2.72 → 2.13 | 0.026 → 0.012 | 2.06 → 1.50 |
| resnet18 | Colab | 133.5–139.6 → 82.2 | 227.3–229.6 → 169.6 | 3232–3255 → 539.7 | 4292–4672 → 674.2 | 4699–5020 → 787.6 |
| | Kaggle | 119.6 → 88.1 | 135.9 → 104.8 | 1656 → 342.8 | 3798 → 528.4 | 2172 → 411.6 |
| transformer_block | Colab | 16.6–17.1 → 13.0 | 63.6–67.0 → 58.0 | 32.9–39.8 → 25.8 | 8.9–19.8 → 2.0 | 15.5–29.5 → **43.5** |
| | Kaggle | 20.4 → 16.1 | 27.0 → 23.6 | 42.7 → 28.6 | 9.0 → 2.1 | 27.0 → 11.7 |

The earlier runs are two on Colab on 2026-12-17 (03:07 UTC at 6eac91d and 03:33 UTC at 7803f8e, with the same compiled
code) and one on Kaggle on 2026-12-19 (36020c0). Two changes since then matter most, and these runs do not measure them
separately:

- **CPU code is compiled with `-O2`; before, it was not optimized.** This explains most of the gain on cpu1, which has
  no communication and no GPU: on a development laptop, the same code ran resnet18 on one rank and one thread in 3121 ms
  at `-O0` and 780 ms at `-O2`. It also speeds up the host-side code of GPU ranks. The GPU's lead over one CPU rank on
  resnet18 was 32x against that unoptimized code.
- **dhir-to-mpi changed.** Ranks exchange a level's outputs with collectives and without a barrier per level, and GPU
  tasks copy contiguous buffers directly, not through a host buffer, and no longer copy in outputs they overwrite. For a
  resnet18 call on gpu1, in the generated code:

  | | Before | Now |
  |---|---|---|
  | Copies | 561 | 434 |
  | Copied to the device | 102 MB | 80 MB |
  | Streams created, synchronized and destroyed | 822 | 150 |

  Its copy and kernel time over the 5 calls fell from 253–260 to 228 ms (Colab) and from 249 to 203 ms (Kaggle), and the
  host-side rest from 87 to 36 ms and from 69 to 47 ms a call.

One configuration got slower: transformer_block on cpu3 on Colab. Its 3 ranks share 2 vCPUs and spend 41% to 88% of their
time in MPI, and its two earlier runs already differed by 1.9x. On Kaggle, with a vCPU per rank, it is 2.3x faster than
before.

## Caveats

- One run of 5 timed calls per host. Colab's and Kaggle's vCPUs are shared, and times vary: Colab's slowest resnet18
  call on cpu1 took 1.9x its fastest, and one of the earlier Colab runs had 2.2x the other's time for transformer_block
  on cpu1.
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
fresh Colab runtime), then `run_gpu_checks.sh` (about 10 minutes). The report's last section is the profiler table of
every run above.
