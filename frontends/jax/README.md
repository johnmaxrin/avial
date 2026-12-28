# The JAX frontend

`export.py --model NAME --out DIR` exports a model of `models.py`, written with JAX, Flax or Keras 3, through StableHLO:

1. `jax.export` writes the jitted model, with its weights as constants, as a portable StableHLO artifact. Keras and
   KerasHub models run on Keras's JAX backend (`model.stateless_call` inside `jax.jit`).
2. torch-mlir's Python package reads the artifact and lowers it to linalg on tensors, with the passes its own StableHLO tests
   use. Before them come `stablehlo-legalize-composite-to-call` and `inline`: `erf` arrives as a `stablehlo.composite` that
   names a function with its decomposition, and `jax.nn.relu` and others are functions of their own.
3. The attributes that only mean something to JAX are removed, and the function gets the name of the model.

The expected outputs are those of `jax.jit` on the CPU, in float32 with `jax_default_matmul_precision = "highest"`. Settings
in `JAX_*` and `KERAS_*` variables or `~/.keras/keras.json` have no effect. The export fails with an `error:` line if the
model does not use one of its inputs, or if JAX would convert one (64-bit numbers become 32-bit). It also fails with an
`error:` line that names the ops of StableHLO without a lowering: the pass that lowers to linalg reports success with such
ops left. `--keep-stablehlo` also writes the StableHLO, as `NAME.stablehlo.mlir`.

A model that takes a dict of arrays, as the KerasHub backbones do, gets one argument for each; `input_names` in
`NAME.json` has their order. A dict of results becomes one result for each, sorted by name.

## Why this route

torch-mlir's package is already what the other frontends lower with, and it contains StableHLO's reader and passes, so
nothing else has to be installed or built. They are in a module without a public name
(`torch_mlir._mlir_libs._stablehlo`), so a new version of torch-mlir may need a change in `import_stablehlo` of
`common/stablehlo_to_linalg.py`, which the `torch_stablehlo` frontend also uses.

The same module can also parse the text of `Exported.mlir_module()`, which gives the same linalg. The exporter uses the
artifact, the format that StableHLO keeps readable between versions.

## Environment

The frontend has an interpreter of its own (`python = "jax"` in `frontend.toml`), named by `$DHIR_PYTHON_JAX`:

```sh
python3 -m venv jax-venv
jax-venv/bin/python -m pip install -r frontends/jax/requirements.txt
jax-venv/bin/python -m pip install --no-deps -r frontends/jax/requirements-no-deps.txt
export DHIR_PYTHON_JAX=$PWD/jax-venv/bin/python
lit -sv tests/linalg/zoo -Dzoo=1 -Dfrontends=jax -Dtiers=2,3 -j1
```

The versions are pinned together: jax 0.12.1 (flax 0.12.12 and keras 3.16.0 cannot be imported with 0.12.2), keras-hub 0.34.1
and torch-mlir 20261001. keras-hub is installed without its dependencies because they include TensorFlow, which it uses only
outside the models built here, mostly to prepare their inputs, such as tokenizing text.

## Model status

At 4 ranks on CPU nodes, on a machine with 2 cores; seconds are export, compile and run together. Weights and inputs are
random. The linalg column counts the named ops, beside `linalg.generic` and `linalg.fill`. The numbers of
`keras_densenet121` were measured with biases of 0; it has not run yet with the weights described below the table.

| Model | Tier | Status | Max abs diff | Peak RSS | Seconds | Named linalg ops | `linalg.generic` |
|-------|------|--------|--------------|----------|---------|------------------|------------------|
| `jax_mlp` | 2 | passes | 2.4e-07 | 0.3 GB | 3 | 2 `matmul` | 6 |
| `nnx_cnn` | 3 | passes | 7.2e-07 | 0.4 GB | 10 | 2 `conv_2d_nhwc_hwcf`, 2 `pooling_nhwc_sum`, 2 `matmul` | 38 |
| `nnx_mixer` | 4 | passes | 1.8e-07 | 0.4 GB | 15 | 1 `conv_2d_nhwc_hwcf`, 1 `matmul` | 175 |
| `nnx_autoencoder` | 4 | passes | 7.7e-07 | 0.4 GB | 14 | 5 `conv_2d_nhwc_hwcf` | 99 |
| `keras_mobilenet_v2` | 3 | passes; also under the mock GPU runtime, on a cluster with a GPU node | 2.8e-05 | 1.0 GB | 98 | 35 `conv_2d_nhwc_hwcf`, 17 `depthwise_conv_2d_nhwc_hwc`, 1 `matmul` | 640 |
| `keras_mobilenet_v3_small` | 4 | passes | 9.1e-06 | 1.2 GB | 125 | 43 `conv_2d_nhwc_hwcf`, 11 `depthwise_conv_2d_nhwc_hwc` | 661 |
| `keras_efficientnet_b0` | 4 | passes | 5.5e-06 | 1.5 GB | 183 | 65 `conv_2d_nhwc_hwcf`, 16 `depthwise_conv_2d_nhwc_hwc`, 1 `matmul` | 1004 |
| `keras_densenet121` | 4 | passes; CI only, for its memory | 1.1e-05 | 3.1 GB | 352 | 120 `conv_2d_nhwc_hwcf`, 3 `pooling_nhwc_sum`, 1 `pooling_nhwc_max`, 1 `matmul` | 1497 |
| `keras_lstm` | 4 | passes | 8.9e-08 | 1.3 GB | 62 | 73 `matmul` | 739 |
| `keras_unet` | 4 | passes | 2.7e-05 | 0.6 GB | 35 | 17 `conv_2d_nhwc_hwcf`, 4 `depthwise_conv_2d_nhwc_hwc` | 202 |
| `keras_convlstm` | 4 | passes | 1.8e-07 | 0.5 GB | 18 | 33 `conv_2d_nhwc_hwcf` | 113 |
| `kh_bert_tiny` | 4 | passes; also under the mock GPU runtime, on a cluster with a GPU node | 4.1e-06 | 0.5 GB | 18 | 1 `matmul` | 217 |
| `kh_gpt2_tiny` | 4 | passes | 3.7e-06 | 0.5 GB | 18 | none | 211 |
| `kh_gemma_tiny` | 4 | passes | 2.4e-06 | 0.5 GB | 18 | none | 214 |
| `kh_vit_tiny` | 4 | passes | 4.1e-06 | 0.6 GB | 51 | 1 `conv_2d_nhwc_hwcf` | 500 |
| `kh_swin_tiny` | 4 | passes | 2.4e-06 | 0.7 GB | 61 | 1 `conv_2d_nhwc_hwcf` | 610 |
| `kh_t5_tiny` | 4 | passes | 1.2e-05 | 0.6 GB | 36 | none | 386 |
| `kh_whisper_tiny` | 4 | passes | 2.0e-06 | 1.2 GB | 80 | 2 `conv_1d_nwc_wcf` | 758 |
| `kh_llama_tiny` | 4 | passes | 8.4e-06 | 0.5 GB | 20 | none | 179 |
| `kh_bloom_tiny` | 4 | passes | 1.9e-06 | 0.5 GB | 19 | none | 241 |
| `kh_mit_tiny` | 4 | passes | 2.9e-06 | 0.6 GB | 31 | 4 `conv_2d_nhwc_hwcf`, 2 `depthwise_conv_2d_nhwc_hwc`, 2 `batch_matmul` | 288 |
| `jax_ops_pool` | 2 | passes | 0 | 0.3 GB | 3 | 1 `pooling_nhwc_max`, 1 `pooling_nhwc_sum` | 2 |
| `jax_ops_cumsum` | 2 | passes | 0 | 0.3 GB | 3 | none | 3 |
| `jax_ops_grouped_conv` | 2 | passes | 3.8e-06 | 0.3 GB | 3 | 1 `depthwise_conv_2d_nhwc_hwcm` | 1 |
| `jax_ops_einsum` | 2 | passes | 9.5e-07 | 0.3 GB | 3 | 1 `batch_matmul` | 1 |
| `jax_ops_gather` | 2 | passes | 0 | 0.3 GB | 3 | none | 15 |
| `jax_ops_conv_1d_3d` | 2 | passes | 3.8e-06 | 0.3 GB | 3 | 1 `conv_1d_nwc_wcf`, 1 `conv_3d_ndhwc_dhwcf`, 1 `pooling_ndhwc_max` | 0 |
| `jax_ops_conv_dilated` | 2 | passes | 3.8e-06 | 0.3 GB | 3 | 2 `conv_2d_nhwc_hwcf` | 0 |
| `jax_ops_reduce` | 2 | passes | 6.0e-08 | 0.3 GB | 3 | none | 22 |
| `jax_ops_slice` | 2 | passes | 0 | 0.3 GB | 3 | none | 10 |
| `jax_ops_integer` | 2 | passes | 0 | 0.3 GB | 3 | none | 25 |
| `jax_ops_resize` | 2 | passes | 2.4e-07 | 0.3 GB | 3 | none | 57 |
| `jax_ops_select` | 2 | passes | 0 | 0.3 GB | 5 | none | 30 |
| `jax_ops_math` | 2 | passes | 1.2e-07 | 0.3 GB | 8 | none | 243 |
| `jax_ops_cummax` | 2 | passes | 0 | 0.3 GB | 3 | none | 4 |
| `jax_ops_softmax` | 2 | passes | 2.4e-07 | 0.3 GB | 3 | none | 22 |
| `jax_ops_concat` | 2 | passes | 0 | 0.3 GB | 3 | none | 15 |
| `jax_ops_int8` | 2 | passes | 0 | 0.3 GB | 3 | 1 `matmul` | 0 |
| `keras_resnet50` | 5 | CI only; not run yet | | | | | |

In the KerasHub models, attention and the dense layers multiply tensors of more than two dimensions, which becomes
`linalg.generic`. Only a product of two matrices becomes `linalg.matmul`, as in the pooling layer of `kh_bert_tiny`, and only
one of two stacks of matrices with a single batch dimension `linalg.batch_matmul`, as in the attention of `kh_mit_tiny`'s
first block, which has one head.

New layers have biases of 0 and scales of 1, so a test would not notice that DHIR leaves out the addition or the
multiplication. KerasHub's weights are drawn for larger widths; at the widths used here they make attention so even that a
mistake in it can stay within the tolerance. The builders therefore change both kinds of weights (`vary` in `models.py`).
This was measured with JAX, on every model above but `keras_densenet121`, `keras_resnet50` and the `jax_ops_*`: leaving out
any one weight, mask or table of positions, or its rows in another order, changes the outputs by more than ten times the
tolerance. The exceptions have no effect by their nature: the biases of an attention's keys and of the second dense layer
over the patches in `nnx_mixer`, which cancel out, the output embedding of `kh_llama_tiny`, which the backbone does not use,
and the mean and variance in `keras_efficientnet_b0`, whose place constants take in the export (without the normalization,
the outputs change as well).

The Keras classifiers are built without their softmax, whose 1000 nearly equal outputs are too close to constant to check.
Their untrained BatchNorm statistics are first set from one batch (`settle_batchnorm` in `models.py`): with mean 0 and
variance 1, the differences between the batch rows shrink from layer to layer until every row gets the same output.

## Unsupported

| Model | Stage | Op / pattern | Diagnostic |
|-------|-------|--------------|------------|
| `jax_ops_scatter` | export | `stablehlo.scatter`, from `x.at[i].add(u)` | `no lowering to linalg for stablehlo.scatter` |
| `jax_ops_topk` | export | `stablehlo.sort`, into which `jax.lax.top_k` is decomposed | `no lowering to linalg for stablehlo.sort` |
| `jax_ops_sort` | export | `stablehlo.sort`, from `jax.numpy.sort` | `no lowering to linalg for stablehlo.sort` |
| `jax_ops_while` | export | `stablehlo.while`, from `jax.lax.fori_loop` | `no lowering to linalg for stablehlo.while` |
| `jax_ops_random` | export | `stablehlo.while`, from `jax.random.uniform` with a Threefry key | `no lowering to linalg for stablehlo.while` |
| `jax_ops_fft` | export | `stablehlo.fft`, from `jax.numpy.fft.rfft` | `no lowering to linalg for stablehlo.fft` |
| `jax_ops_cond` | export | `stablehlo.case`, from `jax.lax.cond` | `no lowering to linalg for stablehlo.case` |
| `kh_mixtral_tiny` | export | `stablehlo.sort`, from the `top_k` that picks each token's experts | `no lowering to linalg for stablehlo.sort` |
| `kh_fnet_tiny` | export | `stablehlo.fft`, which takes the place of attention | `no lowering to linalg for stablehlo.fft` |
| `jax_ops_bfloat16` | compare | `linalg.matmul` on `bf16` | `output 0: max abs diff 0.0625` |
| `keras_nasnet_mobile` | lower-to-llvm | the number of ops: 2273 `linalg.generic`, 196 `linalg.conv_2d_nhwc_hwcf`, 160 `linalg.depthwise_conv_2d_nhwc_hwc` | `LLVM ERROR: out of memory` |

StableHLO's lowering to linalg has no pattern for `scatter`, `sort`, `while`, `case` and `fft`, so the models that stop in the
export do so before DHIR sees them. A loop with a constant number of steps can be written with `fori_loop(..., unroll=True)`,
or `unroll=True` in Keras's recurrent layers, as in `keras_lstm`: that leaves no `while`.

In `jax_ops_bfloat16`, `linalg.matmul` rounds its sum to `bf16` after every addition, while JAX sums in `f32` and rounds once.
Doing the same sum by hand gives JAX's outputs in the second way, and a difference of 0.0625 in the first.

Models with many ops meet another limit: the memory that `dhir-opt --lower-to-llvm` needs grows with their number. With its
address space limited to 6 GB (`ulimit -v`), it stops at `keras_nasnet_mobile` with the diagnostic above; without a limit it
was killed at 4 GB of RAM plus 3 GB of swap. It has not been run with more memory. `dhir-opt` also ran out of memory with the
1917 `linalg.generic` (and 193 `linalg.matmul`) of `keras_lstm` with 32 steps instead of 12, a model of about 90,000 weights.
`keras_densenet121`, with 1497, compiles.
