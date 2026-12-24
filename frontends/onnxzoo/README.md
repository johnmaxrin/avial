# The onnxzoo frontend

ONNX files that other tools made, from the [ONNX Model Zoo](https://github.com/onnx/models), with ONNX Runtime as the
reference. The `onnx` frontend only sees what `torch.onnx.export` writes today; these files come from CNTK, Caffe2, MXNet,
TensorFlow and older versions of PyTorch, with opsets 7 to 18, trained weights, and shapes that are partly symbolic. It needs
the packages of `tests/linalg/requirements-heavy.txt`, for every tier.

`export.py --model NAME --out DIR`
1. looks NAME up in `models.toml`, and fetches its file or takes the one it has kept;
2. makes random inputs from a fixed seed, in the range the entry gives (that of the model's own preprocessing, roughly);
3. runs the file as it is in ONNX Runtime, on one CPU thread with its default graph optimizations: the expected outputs;
4. imports it with `../onnx/import_onnx.py`: the input shapes are fixed, the model is upgraded to opset 20, and torch-mlir's
   ONNX importer turns it into linalg on tensors. The export stops if the module returns other shapes than ONNX Runtime.

To run the tests (`tests/linalg/README.md` has the set-up; `--filter` chooses models by name):

```sh
lit -sv tests/linalg/zoo -Dzoo=1 -Dfrontends=onnxzoo -Dtiers=2,3 -j1
lit -sv tests/linalg/zoo -Dzoo=1 -Dfrontends=onnxzoo -Dtiers=4 -j1 --filter googlenet_12
```

## The files

They come from the organisation [`onnxmodelzoo`](https://huggingface.co/onnxmodelzoo) on the Hugging Face Hub, where the zoo
moved: its `legacy_models` repository has the zoo's validated files, and `<architecture>_Opset<N>` repositories have newer
exports of torchvision and timm models. No login is needed to fetch them, and no file is committed here.

- An entry's `url` names the commit (`revision`) of its repository, and `sha256` the contents. A file with another checksum is
  refused, whether it was just fetched or kept from before.
- A file is kept as `$DHIR_DOWNLOADS/onnxzoo/<first 16 digits of the checksum>.onnx` (default `~/.cache/dhir-downloads`), and
  fetched again if it is missing. An export that is current does not need its file. CI caches the directory, with the
  checksums as the key.
- `inputs` gives an input's shape only where the file leaves dimensions open: then the batch is 6, or 4 for the 416 x 416 images of
  `tinyyolov2_8`. A batch that the file fixes at 1 stays 1. The ranks then share the work along other dimensions, such as the
  channels, so these tests are distributed too: with 4 ranks instead of 1, on 2 cores with 4 threads, `mnist_12` is 3.1
  times as fast, and `squeezenet1_1_7` 2.5 times.

To add a file, copy an entry, and take the checksum from the file's page on the Hub ("SHA256"); see "Adding a model" in
`../README.md`.

## Model status

At 4 ranks on CPU nodes, on a machine with 2 cores; seconds are export, compile and run together. The difference is from ONNX
Runtime's output, and must be within `rtol = atol = 1e-4`, as for all frontends. `googlenet_12` and `efficientnet_lite4_11`
have `atol = 1e-5`: they end in a softmax over 1000 classes, whose median value (1.2e-4 and 3.3e-4) is so near the default
`atol` that it would check little. The two files from MXNet do not record their producer, but have the layer names of MXNet's
Gluon models (`resnetv15_dense0_fwd`).

| Model | Tier | Producer, opset | Batch | Status | Max abs diff | Peak RSS | Seconds |
|-------|------|-----------------|-------|--------|--------------|----------|---------|
| `mnist_12` | 2 | CNTK 2.5.1, 12 | 1 | passes | 7.2e-07 | 0.4 GB | 6 |
| `squeezenet1_1_7` | 3 | MXNet, 7 | 1 | passes | 4.3e-06 | 0.5 GB | 16 |
| `super_resolution_10` | 3 | PyTorch 1.1, 10 | 6 | passes | 1.7e-06 | 0.6 GB | 16 |
| `mobilenetv2_12` | 4 | PyTorch 1.8, 12 | 6 | passes | 1.5e-05 | 1.3 GB | 36 |
| `shufflenet_v2_12` | 4 | PyTorch 1.6, 12 | 1 | passes | 1.0e-05 | 0.9 GB | 45 |
| `resnet18_v1_7` | 4 | MXNet, 8, although its name says 7 | 6 | passes | 7.2e-06 | 2.3 GB | 76 |
| `densenet_12` | 4 | onnx-caffe2, 12 | 1 | passes; CI-only | 4.5e-06 | 3.2 GB | 195 |
| `googlenet_12` | 4 | onnx-caffe2, 12 | 1 | passes | 2.5e-07 | 2.1 GB | 58 |
| `efficientnet_lite4_11` | 4 | tf2onnx 1.7.0, 11 | 1 | passes; CI-only | 1.9e-07 | 4.1 GB | 141 |
| `emotion_ferplus_8` | 4 | CNTK 2.5.1, 8 | 1 | passes | 1.2e-06 | 1.6 GB | 47 |
| `tinyyolov2_8` | 4 | OnnxMLTools 1.5.2, 8 | 4 | passes; CI-only | 2.6e-05 | 3.6 GB | 98 |
| `deit_tiny_patch16_224_17` | 4 | PyTorch 2.1.0, 17 | 1 | passes | 5.0e-06 | 1.0 GB | 63 |
| `efficientnet_b0_17` | 4 | PyTorch 2.1.0, 17 | 1 | passes | 2.6e-06 | 1.9 GB | 64 |
| `mobilenet_v3_small_18` | 4 | PyTorch 2.1.0, 18 | 1 | passes | 1.0e-05 | 0.8 GB | 35 |
| `regnet_y_400mf_18` | 4 | PyTorch 2.1.0, 18 | 1 | passes | 5.8e-06 | 1.8 GB | 55 |
| `xcit_nano_12_p16_224_18` | 4 | PyTorch 2.1.0, 18 | 1 | passes | 8.2e-06 | 2.4 GB | 143 |
| `resnet50_v1_12` | 5 | unknown, 12 | 6 | CI-only, by hand; has not run yet | | | |

CI-only (`local = false`) are the models whose peak is over 3 GB, and tier 5. `mobilenetv2_12` and `resnet18_v1_7` also have a
test on a cluster with a GPU node under the mock GPU runtime, and `frontend-bench.yml` times them.

Among what the files exercise:
- local response normalization (`googlenet_12`), which becomes a 3-D pooling;
- `SAME_UPPER` padding, resolved during the import (`mnist_12`, `emotion_ferplus_8`, `tinyyolov2_8`), and pads that differ
  between the two sides of a dimension (`googlenet_12`, `efficientnet_lite4_11`);
- initializers that are also listed as graph inputs, as files up to IR version 3 must have them (`squeezenet1_1_7`,
  `resnet18_v1_7`, `emotion_ferplus_8`) and some newer ones do (`super_resolution_10`, `tinyyolov2_8`);
- shapes computed at run time: `deit_tiny_patch16_224_17` and `xcit_nano_12_p16_224_18` expand their class token to a shape that is
  computed from constants. torch-mlir does not see through that, so the modules have dynamic `tensor` types and `cf.assert` ops
  inside (the entry function is static), and DHIR takes them. The import warns of them; `import_onnx.py --fold-constants` would
  remove them.

## Unsupported

| Model | Stage | Op / pattern | Diagnostic |
|-------|-------|--------------|------------|
| `resnet50_v1_12_int8` | export | `QLinearAdd` and `QLinearGlobalAveragePool` of ONNX Runtime's own operator set (`com.microsoft`) | `failed to legalize operation 'torch.operator' that was explicitly marked illegal` |

ONNX's shape inference does not know the operators of `com.microsoft`, so their results have no type, and torch-mlir's patterns
for them do not apply. With the types filled in by hand the model imports, but the numbers are wrong (they differ from ONNX
Runtime's by up to 24): for a `QLinearConv` whose weights have a scale per channel, as all 53 of this file have, torch-mlir adds the
integer bias without multiplying it by `x_scale * w_scale`. One such convolution of zeros with bias 100, `x_scale` 0.5 and
`w_scale` [0.1, 0.2] should give [5, 10], as in ONNX Runtime, and imports as [100, 100].

## ONNX operators that need `tm_tensor`

torch-mlir turns some operators into its `tm_tensor` dialect, which `dhir-opt` does not have. None of the files above has one.
Each operator was imported alone, with torch-mlir 20261001:

| ONNX operator | Becomes | Models |
|---------------|---------|--------|
| `ScatterND`, `ScatterElements`, with or without `reduction = "add"` | `tm_tensor.scatter` | `swin_small_cfg` (36) and `swin_t` (54) of the `onnx` frontend, from `ScatterND`: two for each of the 9 assignments that build a mask of the shifted windows, for two and three masks. They depend on constants only: `--fold-constants` removes them |
| `TopK` | `tm_tensor.sort` | none through ONNX; `topk` and `sort` of the `torch` frontend stop at the same op |
| `CumSum` | `tm_tensor.scan` | none through ONNX; `cumsum` of the `torch` frontend stops at the same op |
| `NonZero` | two `tm_tensor.scan` and a `tm_tensor.scatter` | none |

`GatherND` and `GatherElements` need none. `Attention` (opset 23) and `Unique` were tried too: the first fails to import, and the
second crashes torch-mlir. `scatter_add` and `index_put` of the `torch` frontend also stop at `tm_tensor.scatter`.
A compiler that lowers `scatter`, `scan` and `sort` would cover all of these.
