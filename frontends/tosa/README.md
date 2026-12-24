# The TOSA frontend

`export.py --model NAME --out DIR` exports a model of `frontends/torch/models.py` through TOSA, the operator set for
machine-learning accelerators that MLIR has as a dialect, instead of directly to linalg:

1. torch-mlir lowers the model to TOSA (`torch-backend-to-tosa-backend-pipeline`);
2. MLIR's own passes lower that to linalg on tensors, in torch-mlir's bindings. They are the passes torch-mlir runs its own
   TOSA tests with, and then `canonicalize`, which removes the shape constants (`tosa.const_shape`) they leave behind.

The export fails with an `error:` line that names the first op that has no lowering in either step, or that is left after
the second: the passes report success with ops of TOSA left. `--keep-tosa` also writes the TOSA, as `NAME.tosa.mlir`.

The inputs and expected outputs are PyTorch's, those of the torch frontend for the same model, so the two frontends (and the
onnx one) can be compared model by model. What DHIR gets is different linalg (counted with torch-mlir 20261001):

| Ops of `resnet18` | torch | tosa |
|-------------------|-------|------|
| convolutions | 20 `linalg.conv_2d_nchw_fchw` | 20 `linalg.conv_2d_nhwc_fhwc` |
| `linalg.transpose` | 1 | 38 |
| `linalg.generic` | 148 | 167 |
| pooling | 1 `linalg.pooling_nchw_max` | 1 `linalg.pooling_nhwc_max` |
| `linalg.reduce` | 0 | 2 |
| matrix products | 1 `linalg.matmul` | 1 `linalg.batch_matmul` |

`dhir-opt` also reads the TOSA that torch-mlir writes for `mlp`, and lowers it to linalg with the same passes
(`tests/linalg/compile/tosa_to_linalg.mlir`). The exporter does not rely on that.

## Model status

At 4 ranks on CPU nodes, on a machine with 2 cores; seconds are export, compile and run together.

| Model | Tier | Status | Max abs diff | Peak RSS | Seconds |
|-------|------|--------|--------------|----------|---------|
| `mlp` | 2 | passes; also under the mock GPU runtime, on a cluster with a GPU node | 6.0e-08 | 0.5 GB | 4 |
| `argmax_head` | 2 | passes | 6.0e-08 | 0.5 GB | 4 |
| `max_dim` | 2 | passes | 0 | 0.4 GB | 4 |
| `resnet18` | 3 | passes on CPU nodes; does not compile for a cluster with a GPU node (below) | 2.4e-06 | 1.6 GB | 58 |
| `transformer_block` | 3 | passes | 3.3e-07 | 0.5 GB | 6 |
| `resnet18_224` | 4 | passes | 2.7e-06 | 1.6 GB | 79 |
| `mobilenet_v2` | 4 | passes | 3.2e-06 | 1.5 GB | 96 |
| `mobilenet_v3_small` | 4 | passes | 2.1e-07 | 1.3 GB | 72 |
| `efficientnet_b0` | 4 | passes | 8.8e-07 | 2.4 GB | 118 |
| `regnet_x_400mf` | 5 | CI-only, not passed yet: `dhir-opt` was stopped at 6.8 GB (below) | not measured | not measured | not measured |
| `convnext_small_cfg` | 4 | passes | 4.2e-07 | 0.6 GB | 40 |
| `vit_tiny` | 4 | passes | 1.1e-06 | 1.3 GB | 80 |
| `norm_zoo` | 4 | passes | 3.3e-06 | 0.5 GB | 14 |
| `convt_decoder` | 4 | passes | 1.8e-07 | 0.5 GB | 12 |
| `mlp_wide` | 4 | passes | 1.9e-06 | 1.4 GB | 41 |
| `squeezenet1_1` | 4 | passes | 3.6e-07 | 0.6 GB | 35 |
| `bert_tiny` | 4 | passes | 1.4e-06 | 0.8 GB | 64 |
| `qwen3_tiny` | 4 | passes | 1.8e-06 | 0.6 GB | 30 |
| `reductions` | 2 | passes | 9.5e-07 | 0.4 GB | 9 |
| `gru` | 3 | passes | 3.6e-07 | 1.1 GB | 37 |
| `lstm` | 3 | passes | 4.5e-07 | 1.0 GB | 35 |

## Unsupported

| Model | Stage | Op / pattern | Diagnostic |
|-------|-------|--------------|------------|
| `resnet18` on a cluster with a GPU node (`tests/configs/system_config_3_hetero.json`) | dhir-to-mpi | the `linalg.reduce` of the global average pool, `tosa.reduce_sum` | `'memref.store' uses device memory on the host; only gpu.memcpy may copy between host and device` |
| `t5_tiny` | export | the relative position buckets, 64-bit integers | `'arith.extsi' op operand type 'i64' and result type 'i16' are cast incompatible` |
| `swin_small_cfg` | export | the slices of `torch.roll`, which shifts the windows: their length is unknown (`?`) in the types | `failed to legalize operation 'torch.aten.slice.Tensor' that was explicitly marked illegal` |

TOSA has no grouped convolution, so the grouped ones of the 22 blocks of `regnet_x_400mf` become one convolution per group,
380 of the export's 429 convolutions, and `dhir-opt` was stopped at 6.8 GB of memory and swap at 4 ranks (2.6 GB is the largest
process through the torch frontend). Its test is in tier 5, which only runs by hand.
