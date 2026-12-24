# The onnx frontend

`export.py --model NAME --out DIR` exports a model of `frontends/torch/models.py` with `torch.onnx.export`, and
`import_onnx.py` turns an ONNX file into linalg on tensors with torch-mlir's ONNX importer. `models.toml` lists the models and
their tests. The section "ONNX" of `frontends/README.md` has more.

Both models of the manifest, `mlp` (tier 2) and `resnet18` (tier 3), pass at 4 ranks.

## Unsupported

No model of the manifest. `swin_t`, which is not in it, exports, but with `tm_tensor.scatter`, an op of a dialect that
`dhir-opt` does not know.
