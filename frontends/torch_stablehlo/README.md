# The torch_stablehlo frontend

`export.py --model NAME --out DIR` exports a model of `frontends/torch/models.py` through StableHLO, instead of directly to
linalg:

1. torch-mlir lowers the model to StableHLO (`torch-backend-to-stablehlo-backend-pipeline`);
2. `common/stablehlo_to_linalg.py` lowers that to linalg on tensors, with the passes the `jax` frontend uses.

The export fails with an `error:` line that names the first op that has no lowering in the first step, or the ops of StableHLO
that are left after the second. `--keep-stablehlo` also writes the StableHLO, as `NAME.stablehlo.mlir`.

It runs in the environment of the `torch` frontend; JAX is not needed. The inputs and expected outputs are PyTorch's, those
of the torch frontend for the same model, so the two (and `onnx` and `tosa`) can be compared model by model. When a JAX
model fails, a similar model of this frontend shows whether the lowering of StableHLO is the cause, or what JAX writes.

What DHIR gets is different linalg from the other frontends' (counted with torch-mlir 20261001):

| Ops of `resnet18` | torch | tosa | torch_stablehlo |
|-------------------|-------|------|-----------------|
| convolutions | 20 `linalg.conv_2d_nchw_fchw` | 20 `linalg.conv_2d_nhwc_fhwc` | 20 `linalg.generic` with 7 loops |
| `linalg.generic`, with those | 148 | 167 | 264 |
| pooling | 1 `linalg.pooling_nchw_max` | 1 `linalg.pooling_nhwc_max` | 1 `linalg.generic` |
| `linalg.reduce` | 0 | 2 | 0 |
| matrix products | 1 `linalg.matmul` | 1 `linalg.batch_matmul` | 1 `linalg.matmul` |

StableHLO's lowering has named convolutions only for channels in the last dimension, which JAX's models have and PyTorch's
do not. A concatenation becomes a `linalg.generic` that picks its operand with `scf.if`, element by element.

## Model status

At 4 ranks on CPU nodes, on a machine with 2 cores; seconds are export, compile and run together.

| Model | Tier | Status | Max abs diff | Peak RSS | Seconds | `linalg.generic` | Named linalg ops |
|-------|------|--------|--------------|----------|---------|------------------|------------------|
| `mlp` | 2 | passes; also under the mock GPU runtime, on a cluster with a GPU node | 6.0e-08 | 0.4 GB | 8 | 16 | 2 `matmul` |
| `argmax_head` | 2 | passes | 6.0e-08 | 0.4 GB | 6 | 19 | 2 `matmul` |
| `max_dim` | 2 | passes | 0 | 0.4 GB | 5 | 3 | none |
| `resnet18` | 3 | passes on CPU nodes; does not compile for a cluster with a GPU node (below) | 3.8e-06 | 2.4 GB | 75 | 264 | 1 `matmul` |
| `transformer_block` | 3 | passes | 4.8e-07 | 0.5 GB | 8 | 130 | 3 `matmul`, 3 `batch_matmul` |
| `mobilenet_v2` | 4 | passes | 3.5e-06 | 1.3 GB | 80 | 702 | 1 `matmul` |
| `vit_tiny` | 4 | passes | 1.3e-06 | 1.1 GB | 100 | 731 | 19 `matmul`, 18 `batch_matmul` |
| `norm_zoo` | 4 | passes | 7.9e-06 | 0.5 GB | 9 | 125 | none |
| `convt_decoder` | 4 | passes | 1.2e-07 | 0.5 GB | 7 | 45 | none |
| `convnext_small_cfg` | 4 | passes | 5.1e-07 | 0.8 GB | 77 | 554 | 13 `matmul` |
| `regnet_x_400mf` | 4 | passes | 2.1e-05 | 2.1 GB | 135 | 887 | 1 `matmul` |
| `lraspp_mbv3` | 4 | passes | 5.5e-06 | 1.7 GB | 93 | 920 | none |
| `bert_tiny` | 4 | passes | 1.4e-06 | 0.8 GB | 58 | 530 | 25 `matmul`, 8 `batch_matmul` |
| `gpt2_tiny` | 4 | passes | 1.7e-06 | 0.8 GB | 43 | 394 | 17 `matmul`, 8 `batch_matmul` |
| `t5_tiny` | 4 | passes | 5.2e-06 | 0.5 GB | 35 | 327 | 33 `matmul`, 12 `batch_matmul` |
| `gru` | 3 | passes | 3.6e-07 | 0.6 GB | 52 | 397 | 32 `matmul`, 1 `batch_matmul` |

## Unsupported

| Model | Stage | Op / pattern | Diagnostic |
|-------|-------|--------------|------------|
| `swin_small_cfg` | export | the attention mask, which `torchvision` fills slice by slice (`mask[a, b] = n`, with `a` and `b` slices from the end) | `MemoryError: std::bad_alloc` |
| `resnet18` on a cluster with a GPU node (`tests/configs/system_config_3_hetero.json`) | dhir-to-mpi | the convolutions: each a `linalg.generic` whose first loop is a reduction | `'memref.store' uses device memory on the host; only gpu.memcpy may copy between host and device` |

torch-mlir's `torch-backend-to-stablehlo-backend-pipeline` runs out of memory on such assignments. The diagnostic is that of
an export with its address space limited to 9 GB (`ulimit -v`); without a limit it was killed at 4 GB of RAM plus 3 GB of
swap. Nine assignments on a 14 x 14 tensor, alone in a model, are enough to exceed a limit of 5.5 GB. Swin's other patterns,
tried one by one, get through it: `torch.roll`, the table of relative positions, the windows and `masked_fill`. The jax
frontend's `kh_swin_tiny` passes.
