# The ML models on a GPU: numbers from Colab's Tesla T4

What the GPU path of the linalg pipeline does on a real GPU: mlp, resnet18 and transformer_block, compiled by
`dhir-opt` from their torch-mlir exports, run on the free Tesla T4 that Google Colab provides, next to the same models
on the same VM's CPU. Anyone can rerun them: `tools/colab/make_bundle.sh`, then the steps in `tools/colab/COLAB.md`.

## Setup

| | |
|---|---|
| Date | 2026-12-17, two runs: 03:07 UTC (commit 6eac91d) and 03:33 UTC (7803f8e, GPU path on by default); same compiled code |
| GPU | Tesla T4 (sm_75, 15 GB), driver 580.82.07, CUDA 13.0 |
| Host | Colab VM, Ubuntu 24.04, **2 vCPUs**, 12 GB |
| Software | LLVM/MLIR 23.1.8 (apt.llvm.org), Open MPI 4.1.6, kernels embedded as PTX (JIT-compiled by the driver at load) |
| Harness | `tools/colab/gpu_checks.py`, check (d)/(f): a driver from `emit_driver.py --bench 5 --warmup 1`, linked with the profiler |

Configs (`tests/configs/`; they are written for the cluster's sm_61 GPUs, and the kit retargeted them to the T4's
sm_75, as `setup.sh` arranges through `DHIR_GPU_ARCH`):

| Name | Config | Ranks |
|---|---|---|
| gpu1 | `system_config_1_gpu.json` | 1 rank on a GPU node |
| gpu2 | `system_config_2_gpu.json` | 2 ranks on GPU nodes, **sharing the one T4** |
| hetero | `system_config_3_hetero.json` | 1 GPU rank + 2 CPU ranks, one MPMD launch |
| cpu1 | `system_config_1_cpu.json` | 1 CPU rank (GPU hidden) |
| cpu3 | `system_config_3_cpu.json` | 3 CPU ranks (GPU hidden) |

Each run checks the first call against PyTorch, makes 1 warm-up call, then times 5 calls. "Per call" is the slowest
rank's mean over those 5. The first call also includes one-time setup: on a GPU rank that is mostly the CUDA context
and the driver compiling the PTX.

## Correctness

Every run matches PyTorch. Largest absolute difference:

| Model | gpu1, gpu2 | hetero | cpu1, cpu3 |
|---|---|---|---|
| mlp | 5.96e-08 | 5.96e-08 | 5.96e-08 |
| resnet18 | 3.34e-06 | 2.62e-06 | 3.81e-06 |
| transformer_block | 4.77e-07 | 4.77e-07 | 3.28e-07 |

The small kernels (matmul, conv2d, pool2d, matmul+relu, row argmax, exp, erf) also pass on gpu1, gpu2 and hetero
against their C references, and compute-sanitizer memcheck finds no errors or leaks in `matmul_odd`.

## Time per call

Per-call time in ms, as run 1 / run 2:

| Model | gpu1 | gpu2 | hetero | cpu1 | cpu3 |
|---|---|---|---|---|---|
| mlp | 1.89 / 1.06 | 7.70 / 6.56 | 2.17 / 2.19 | 0.021 / 0.026 | 1.14 / 1.15 |
| resnet18 | 139.6 / 133.5 | 227.3 / 229.6 | 3232 / 3255 | 4672 / 4292 | 5020 / 4699 |
| transformer_block | 17.1 / 16.6 | 67.0 / 63.6 | 39.8 / 32.9 | 8.9 / 19.8 | 29.5 / 15.5 |

First call, in ms (run 1): mlp 402 (gpu1), 9 (cpu1); resnet18 1568 (gpu1), 4684 (cpu1); transformer_block 788
(gpu1), 19 (cpu1).

- **resnet18:** one GPU is 32–33x faster per call than one CPU rank on the same VM.
- **transformer_block:** roughly break-even. The GPU took 16.6–17.1 ms, but the CPU rank's time doubled between the two
  runs (8.9 and 19.8 ms), so there is no stable ratio.
- **mlp:** too small for the GPU. A call is 5 small kernels, and copies and launches cost 40–90x the CPU's 21–26 µs.
- **gpu2** is slower than gpu1 for every model: its two ranks split the work and then compete for the one T4 (and, with
  MPI, for the 2 vCPUs). It is a check that two GPU ranks work, not a scaling result.
- **hetero** runs at the speed of its CPU ranks. The GPU rank finishes its share and waits: resnet18's GPU rank spends
  14.4 of its 16.2 s in MPI_Barrier.

## Where a GPU rank's time goes

From the profiler, over the 5 timed calls of run 1, for the GPU rank (rank 0). GPU memcpy is timed until the copy has
finished; GPU sync is the time spent waiting in `mgpuStreamSynchronize`, mostly for kernels.

| Model, config | Copies | Copy time (ms) | GPU sync (ms) | Rank's wall time (ms) | Copies' share |
|---|---|---|---|---|---|
| mlp, gpu1 | 95 | 1.3 | 0.18 | 9.5 | 14% |
| mlp, gpu2 | 95 | 28.0 | 0.18 | 38.5 | 73% |
| resnet18, gpu1 | 2805 | 259.6 | 5.0 | 698.2 | 37% |
| resnet18, gpu2 | 2805 | 560.9 | 6.0 | 1136.7 | 49% |
| resnet18, hetero | 2805 | 393.6 | 5.3 | 16159.5 | 2% |
| transformer_block, gpu1 | 1130 | 21.7 | 1.6 | 85.5 | 25% |
| transformer_block, gpu2 | 1130 | 212.0 | 2.9 | 334.9 | 63% |

Run 2 agrees: resnet18 on gpu1 made 2805 copies taking 253.4 of 667.3 ms (38%).

- **Copies are the largest GPU cost, by design for now.** Each GPU task copies its inputs, weights included, to the GPU
  on every call, and its outputs back. Keeping weights on the device is out of scope for this branch.
  - For resnet18 the weights alone are about 47 MB a call (11.7 M float parameters), in about 52 ms of copies: under
    1 GB/s, well below the T4's PCIe link.
  - Likely causes, not measured separately: the copies are from pageable host memory, and each is followed by a
    synchronization.
- **The kernels themselves are fast.** Waiting for them (GPU sync) is about 1 ms of resnet18's ~135 ms per call.
- **The rest of a GPU rank's time is host-side work.** For resnet18 on gpu1, 698 ms − 260 ms of copies − 5 ms of sync
  leaves about 87 ms a call. This time was not broken down further. It includes:
  - staging each operand through a host buffer before the device copy;
  - allocating and freeing device buffers on every call (2805 copies, about as many allocations);
  - the code every rank runs outside tasks.
- **Sharing one T4 between two ranks (gpu2) more than doubles copy time,** because each rank's copies wait behind the
  other's work.

## Caveats

- 5 timed calls per run, and two runs. The CPU numbers vary noticeably between the runs: transformer_block on cpu1
  took 8.9 ms in one and 19.8 ms in the other. Colab's vCPUs are shared.
- The VM has 2 vCPUs, so the 3-rank configs (hetero, cpu3) are oversubscribed: they show that the configurations work,
  not how they scale.
- One GPU: gpu2's ranks share it, so there is no multi-GPU result.
- Colab's hardware and driver can change between sessions. The report header of each run records what it ran on.

## Reproducing

```sh
tools/colab/make_bundle.sh        # here: build/colab/dhir-bundle-<sha>.tar.gz
```

Then follow `tools/colab/COLAB.md`: upload the bundle, run `setup.sh` (about 5 minutes on a fresh runtime), then
`run_gpu_checks.sh` (about 10 minutes). The report's last section is the profiler table of every run above.
