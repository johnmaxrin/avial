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
```

## Contract between a frontend and the rest

A frontend writes, for a model `NAME`, into one directory:

| File | Contents |
|------|----------|
| `NAME.mlir` | tensor-level module (Linalg on tensors, plus `arith`, `math`, `tensor`); entry function `@NAME`, static shapes |
| `NAME.in<i>.bin` | input `i`: raw, little-endian, row-major |
| `NAME.expected<j>.bin` | what the framework computes for result `j`, same layout |
| `NAME.json` | entry function, input and result shapes and dtypes, frontend and versions |

A frontend is a directory `frontends/<frontend>/` with an `export.py` that takes
`--model NAME --out DIR`, writes the files above into `DIR`, and exits non-zero with an
`error:` line when it cannot; `conformance.py --frontend <frontend>` runs it so.

The entry function takes and returns only tensors of `f32`, `f64`, `i64`, `i32`, `i16`, `i8` or
`i1` (stored one byte per element), without encodings, and its name is a C identifier.
`emit_driver.py` needs only `NAME.mlir`: after bufferization as the tests do it
(`dhir-opt --dhir-bufferize`), the entry function takes every input and then every result as a
memref descriptor, which the generated driver passes. A new frontend (ONNX, JAX, ...) that writes
these files gets the driver and the conformance runs for free.

## Usage

The tier-2 and tier-3 tests use the venv from `tests/linalg/requirements.txt`.

```sh
py=.venv-linalg-tests/bin/python
$py frontends/torch/export.py --model resnet18 --out /tmp/r18
python3 frontends/common/emit_driver.py /tmp/r18/resnet18.mlir -o /tmp/r18/driver.c
bash tests/tools/build_and_run_mpi.sh /tmp/r18/resnet18.mlir --driver /tmp/r18/driver.c --np 4 -- /tmp/r18/resnet18

$py frontends/common/conformance.py --models mlp,resnet18,transformer_block --np 4,8 --work /tmp/conf --report results.md
```

`export.py --output-type tosa|stablehlo` writes the other torch-mlir backends; the DHIR pipeline
takes `linalg-on-tensors`.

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
| `mlp` | passes; tier 2 (`mlp.test` at 4 ranks, `conformance.test` at 8) |
| `argmax_head` | passes; tier 2 (`argmax_head.test`, 4 ranks): `mlp`, then `torch.argmax(logits, dim=1)`, an int64 output |
| `max_dim` | passes; tier 2 (`max_dim.test`, 4 ranks): `torch.max(x, dim=1)`, values and int64 indices |
| `resnet18` | passes; tier 3 (`resnet18.test`, 4 ranks) |
| `transformer_block` | passes; tier 3 (`transformer_block.test`, 4 ranks) |
