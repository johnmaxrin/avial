# The torch frontend

`export.py --model NAME --out DIR` exports a model of `models.py` with torch-mlir's FX importer, directly to linalg on
tensors. `models.toml` lists the models and their tests. `frontends/README.md` has the contract, how to add a model, and the
status of the hand-written tests of tiers 2 and 3; `tests/linalg/README.md` has the outcomes and timings of those of tiers 4 and
5. The models with a generated test are below.

An export is skipped while the scripts, its arguments and the versions of its packages stay the same. A model built with
transformers or timm has to be listed in `MODEL_PACKAGES` in `exporting.py`, so that this package's version counts too, also
for the exports through the other frontends that take these models; the export of a model that is not listed fails. A builder
that uses another package needs a new key there; the export does not check that, `tests/python/test_export.py` does.

## Hugging Face models

Classes of [transformers](https://github.com/huggingface/transformers) made from small configurations with random weights;
nothing is downloaded. Attention is transformers' `eager` implementation unless the name says `sdpa`, and there is no
key-value cache. One run each on a machine with 2 cores, at 4 ranks with one thread per rank; seconds are export, compile and
run together, peak RSS is the largest process.

| Model | Params | Max abs diff | Seconds | Peak RSS |
|-------|--------|--------------|---------|----------|
| `bert_tiny` | 3.77 M | 1.4e-06 | 39 | 0.78 GB |
| `gpt2_tiny` | 3.70 M | 1.6e-06, next tokens equal | 40 | 0.78 GB |
| `llama_tiny` | 2.41 M | 1.8e-06 | 24 | 0.59 GB |
| `llama_tiny_sdpa` | 2.41 M | 1.5e-06 | 26 | 0.60 GB |
| `bart_tiny` | 1.07 M | 6.0e-07 | 33 | 0.55 GB |
| `t5_tiny` | 0.79 M | 5.2e-06 | 29 | 0.53 GB |
| `bloom_tiny` | 0.65 M | 9.5e-07 | 18 | 0.54 GB |
| `qwen3_tiny` | 2.41 M | 1.7e-06 | 28 | 0.60 GB |
| `whisper_tiny_enc` | 0.50 M | 9.5e-07 | 19 | 0.53 GB |
| `wav2vec2_tiny` | 0.32 M | 2.8e-06 | 22 | 0.52 GB |
| `bert_base` | 109.48 M | tier 5, not run yet | | |
| `gpt2_small` | 124.44 M | tier 5, not run yet | | |

torch-mlir decomposes `scaled_dot_product_attention` into matrix products and a softmax, so `llama_tiny_sdpa` reaches the
compiler without a `tm_tensor.attention`. `bloom_tiny` has no attention mask, from which the model would compute positions
with a cumulative sum. The masks of `bert_tiny` and `qwen3_tiny` leave out padding at the end of some rows; those of `gpt2_tiny`
and the two Llama models are all ones, and `bart_tiny` and `t5_tiny` are given none.

`bert_tiny`, `gpt2_tiny`, `llama_tiny`, and of the models below `deit_tiny_distilled` and `shufflenet_v2_x0_5`, also have a test on
a cluster with a GPU node, under the mock GPU runtime (`NAME_hetero.test`). It needs a CUDA toolkit; so far these programs were
only compiled and run without one, with an empty stand-in for CUDA's math library.

## timm models

[timm](https://github.com/huggingface/pytorch-image-models) networks with random weights and 100 classes; nothing is
downloaded. Several of timm's initial values would make an untrained block add nothing that a test could see (layer scales of
1e-5, zero weights in the last BatchNorm of a branch, a zero head); the builders set them, and say to what. Measured as above;
a model whose peak is over 3 GB is not run on a small machine (`local = false`).

| Model | Params | Max abs diff | Seconds | Peak RSS |
|-------|--------|--------------|---------|----------|
| `deit_tiny_distilled` | 5.54 M | 8.8e-07 | 112 | 1.17 GB |
| `mobilevit_xxs` | 0.98 M | 2.8e-07 | 131 | 1.44 GB |
| `levit_128s` | 7.08 M | 4.2e-06 | 82 | 1.44 GB |
| `mixer_s16` | 17.46 M | 4.2e-07 | 103 | 1.79 GB |
| `poolformer_s12` | 11.45 M | 1.8e-06 | 169 | 3.75 GB |
| `ghostnet_100` | 4.03 M | 5.3e-07 | 93 | 1.89 GB |
| `hrnet_w18_small` | 11.34 M | 3.2e-06 | 138 | 2.93 GB |
| `dla34` | 15.28 M | 5.3e-05 | 126 | 3.69 GB |
| `efficientvit_b0` | 2.26 M | 2.4e-06 | 51 | 0.70 GB |
| `fastvit_t8` | 3.30 M | 3.9e-07 | 52 | 1.38 GB |
| `edgenext_xx_small` | 1.17 M | 5.4e-07 | 83 | 0.89 GB |
| `swin_tiny_timm` | 27.60 M | tier 5, not run yet | | |

## More torchvision models

Next to the hand-written tests of `tests/linalg/README.md`, measured as above. `swin_small_cfg` is a small `swin_t`.

| Model | Params | Max abs diff | Seconds | Peak RSS |
|-------|--------|--------------|---------|----------|
| `squeezenet1_1` | 1.24 M | 8.3e-07 | 24 | 0.59 GB |
| `shufflenet_v2_x0_5` | 1.37 M | 5.4e-06 | 46 | 0.53 GB |
| `densenet121` | 7.98 M | 5.1e-06 | 156 | 2.85 GB |
| `googlenet` | 6.62 M | 1.2e-05 | 82 | 1.90 GB |
| `mnasnet0_5` | 2.22 M | 8.3e-06 | 61 | 0.74 GB |
| `mc3_18` | 11.70 M | 5.7e-07 | 98 | 2.58 GB |
| `ssdlite_body` | 3.44 M | 2.7e-05 | 109 | 1.73 GB |
| `swin_small_cfg` | 0.31 M | 2.1e-06 | 46 | 0.49 GB |
| `r3d_18` | 33.37 M | tier 5, not run yet | | |
| `maxvit_t` | 30.92 M | tier 5, not run yet | | |
| `inception_v3` | 23.83 M | tier 5, not run yet | | |

The exporter copies a parameter or buffer that indexes a tensor before torch-mlir's importer sees it (`export_program` in
`exporting.py`), which otherwise stops with `Heterogeneous lists are not supported`. `swin_t`, `swin_small_cfg` and `levit_128s`,
whose attention bias is looked up in a table, need that. The tables and heads of the Swin models and of `maxvit_t` are drawn
again with larger weights: with torchvision's, `swin_small_cfg` would pass without the bias.

## Operations and recurrent layers

Written by hand in `models.py`: `reductions` (tier 2) has sums, means, variance, maximum, argmin, logsumexp and the 2-norm over
rows and columns, a sum over the batch and a bool output; `gru` and `lstm` (tier 3) are one layer of 32 steps, which PyTorch
unrolls.

| Model | Params | Max abs diff | Seconds | Peak RSS |
|-------|--------|--------------|---------|----------|
| `reductions` | 0 | 9.5e-07, integers and bools equal | 9 | 0.43 GB |
| `gru` | 0.39 M | 3.6e-07 | 41 | 0.58 GB |
| `lstm` | 0.53 M | 4.5e-07 | 37 | 0.69 GB |

## Unsupported

| Model | Stage | Op / pattern | Diagnostic |
|-------|-------|--------------|------------|
| `topk`, `sort` | dhir-bufferize | `tm_tensor.sort` | ``Dialect `tm_tensor' not found for custom op 'tm_tensor.sort'`` |
| `cumsum` | dhir-bufferize | `tm_tensor.scan` | the same for `tm_tensor.scan` |
| `scatter_add`, `index_put` | dhir-bufferize | `tm_tensor.scatter` | the same for `tm_tensor.scatter` |
| `efficientnet_b0_b24` | lower-to-llvm | 611 linalg ops on 16 ranks | `LLVM ERROR: out of memory` |

torch-mlir lowers the first five to its own `tm_tensor` dialect, which `dhir-opt` does not read. They have no test; a hand-written
one checks that `efficientnet_b0_b24` still fails that way ("Known limits" in `tests/linalg/README.md`).
