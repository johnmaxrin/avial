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

## Unsupported

No model of the manifest is unsupported on CPU nodes.

| Model | Stage | Op / pattern | Diagnostic |
|-------|-------|--------------|------------|
| `resnet18` on a cluster with a GPU node (`tests/configs/system_config_3_hetero.json`) | dhir-to-mpi | the `linalg.reduce` of the global average pool, `tosa.reduce_sum` | `'memref.store' uses device memory on the host; only gpu.memcpy may copy between host and device` |
