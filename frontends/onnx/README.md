# The onnx frontend

`export.py --model NAME --out DIR` exports a model of `frontends/torch/models.py` with `torch.onnx.export`, and
`import_onnx.py` turns an ONNX file into linalg on tensors with torch-mlir's ONNX importer. `models.toml` lists the models and
their tests. The section "ONNX" of `frontends/README.md` has more.

## Model status

At 4 ranks on CPU nodes, on a machine with 2 cores; seconds are export, compile and run together. The expected outputs are
PyTorch's, so the differences compare with those of the torch frontend.

| Model | Tier | Status | Max abs diff | Peak RSS | Seconds |
|-------|------|--------|--------------|----------|---------|
| `mlp` | 2 | passes | not measured | not measured | not measured |
| `resnet18` | 3 | passes | not measured | not measured | not measured |
| `transformer_block` | 3 | passes | 4.8e-07 | 0.5 GB | 12 |
| `bert_tiny` | 4 | passes | 1.9e-06 | 0.8 GB | 43 |
| `gpt2_tiny` | 4 | passes | 1.7e-06 | 0.8 GB | 38 |
| `llama_tiny` | 4 | passes | 1.4e-06 | 0.7 GB | 28 |
| `bart_tiny` | 4 | passes | 6.0e-07 | 0.6 GB | 42 |
| `vit_tiny` | 4 | passes | 1.1e-06 | 0.6 GB | 54 |
| `mobilenet_v2` | 4 | passes | 3.3e-06 | 1.3 GB | 45 |
| `efficientnet_b0` | 4 | passes | 9.2e-07 | 1.9 GB | 73 |
| `deeplabv3_mbv3` | 4 | passes | 1.1e-05 | 2.9 GB | 104 |
| `squeezenet1_1` | 4 | passes | 8.3e-07 | 0.6 GB | 24 |
| `shufflenet_v2_x0_5` | 4 | passes | 4.8e-06 | 0.6 GB | 29 |
| `mc3_18` | 4 | passes | 7.5e-07 | 2.6 GB | 90 |
| `t5_tiny` | 4 | passes | 5.2e-06 | 0.6 GB | 30 |
| `qwen3_tiny` | 4 | passes | 1.8e-06 | 0.6 GB | 30 |
| `reductions` | 2 | passes | 9.5e-07 | 0.5 GB | 10 |
| `swin_small_cfg` | 4 | passes | 2.1e-06 | 0.6 GB | 50 |
| `swin_t` | 5 | CI-only, by hand; only its export has run | | | |

## Unsupported

| Model | Stage | Op / pattern | Diagnostic |
|-------|-------|--------------|------------|
| `gru`, `lstm` | dhir-bufferize | an `scf.for` that carries the hidden state as a tensor | `Yield operand #1 is not equivalent to the corresponding iter bbArg` |

ONNX has the recurrent layers as single operators, which torch-mlir's importer turns into a loop over the steps. Through the torch
and TOSA frontends the steps are unrolled, and both layers pass.

The two Swin models are imported with `import_onnx.py`'s constant folding (`FOLD_CONSTANTS` in `export.py`). Without it, the
assignments that build the masks of their shifted windows become `tm_tensor.scatter`, which `dhir-opt` does not have.
`frontends/onnxzoo/README.md` lists the ONNX operators that need `tm_tensor`.
