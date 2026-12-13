# Frontends

Scripts that bring models from ML frameworks into DHIR, and the harness that checks the result
against the framework. Framework code lives only here, in Python; `dhir-opt` reads the MLIR they
write.

```
frontends/
  torch/export.py         PyTorch -> tensor-level MLIR (torch-mlir), inputs, golden outputs
  torch/models.py         the models export.py knows by name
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

`emit_driver.py` needs only `NAME.mlir`: after bufferization as the tests do it
(`--one-shot-bufferize=bufferize-function-boundaries --buffer-results-to-out-params=modify-public-functions=true`),
the entry function takes every input and then every result as a memref descriptor, which the
generated driver passes. A new frontend (ONNX, JAX, ...) that writes these files gets the driver
and the conformance runs for free.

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
