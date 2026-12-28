"""JAX, Flax and Keras models that export.py knows by name.

Each entry of MODELS takes a seed and returns (apply, params, inputs). apply(params, *inputs) runs the model in
inference mode; params are its weights, a pytree of arrays; inputs are its example inputs, a tuple of numpy arrays. For
a model that takes one dict of arrays, inputs is that dict and the call is apply(params, inputs); the exported function
then has one argument for each entry, in the dict's order. Weights and inputs are random but seeded, so an export is
reproducible; nothing downloads pretrained weights.
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def images(seed, *shape):
    """A standard normal array of this shape (images are NHWC)."""
    return np.random.default_rng(seed).standard_normal(shape, np.float32)


def pixels(seed, *shape):
    """Images with values from 0 to 255, NHWC, for models that begin with their own scaling."""
    return np.random.default_rng(seed).uniform(0, 255, shape).astype(np.float32)


def vary(seed, weights, spread=None):
    """The arrays of weights, changed so that a test notices when one of them is ignored or read in the wrong order.
    Layers begin with biases of 0 (or near 1e-6) and scales of 1, and leaving out such an addition or multiplication
    changes nothing, so vectors and nearly constant arrays get noise with a standard deviation of 0.1. If spread is
    given, other arrays with a standard deviation below 0.05 lose their mean and are multiplied by spread."""
    rng = np.random.default_rng(seed)
    varied = []
    for w in weights:
        if jnp.issubdtype(w.dtype, jnp.floating):
            w = np.asarray(w)
            if w.ndim < 2 or w.std() < 1e-3:
                w = w + 0.1 * rng.standard_normal(w.shape, np.float32)
            elif spread and w.std() < 0.05:
                w = np.float32(spread) * (w - w.mean())
        varied.append(w)
    return varied


def jax_mlp(seed):
    """Two dense layers with a ReLU between them, in plain jax.numpy.
    Input 6 x 8; batch 6 is not divisible by 4 ranks."""
    w1, w2 = images(seed + 1, 8, 16) / np.float32(np.sqrt(8)), images(seed + 2, 16, 8) / 4
    b1, b2 = images(seed + 3, 16) / 10, images(seed + 4, 8) / 10

    def apply(params, x):
        (w1, b1), (w2, b2) = params
        return jax.nn.relu(x @ w1 + b1) @ w2 + b2

    return apply, [(w1, b1), (w2, b2)], (images(seed, 6, 8),)


def nnx_model(seed, model, *inputs):
    """(apply, params, inputs) of a Flax NNX module, whose weights and BatchNorm statistics go through vary."""
    from flax import nnx

    graphdef, state = nnx.split(model)
    leaves, tree = jax.tree.flatten(state)
    return lambda params, *xs: nnx.merge(graphdef, params)(*xs), jax.tree.unflatten(tree, vary(seed, leaves)), inputs


def nnx_cnn(seed):
    """The CNN of the Flax NNX MNIST tutorial, typed in from its documentation
    (https://github.com/google/flax/blob/0cd5f1fae8df4b72833ecb2d3d8ab966ac62a811/docs_nnx/mnist_tutorial.md), in the
    view the tutorial evaluates it with: no dropout, and BatchNorm with its running statistics.
    Input 6 x 28 x 28 x 1; 824,650 parameters."""
    from flax import nnx

    class CNN(nnx.Module):
        def __init__(self, *, rngs):
            self.conv1 = nnx.Conv(1, 32, kernel_size=(3, 3), rngs=rngs)
            self.batch_norm1 = nnx.BatchNorm(32, rngs=rngs)
            self.dropout1 = nnx.Dropout(rate=0.025)
            self.conv2 = nnx.Conv(32, 64, kernel_size=(3, 3), rngs=rngs)
            self.batch_norm2 = nnx.BatchNorm(64, rngs=rngs)
            self.avg_pool = partial(nnx.avg_pool, window_shape=(2, 2), strides=(2, 2))
            self.linear1 = nnx.Linear(3136, 256, rngs=rngs)
            self.dropout2 = nnx.Dropout(rate=0.025)
            self.linear2 = nnx.Linear(256, 10, rngs=rngs)

        def __call__(self, x, rngs=None):
            x = self.avg_pool(nnx.relu(self.batch_norm1(self.dropout1(self.conv1(x), rngs=rngs))))
            x = self.avg_pool(nnx.relu(self.batch_norm2(self.conv2(x))))
            x = x.reshape(x.shape[0], -1)  # flatten
            x = nnx.relu(self.dropout2(self.linear1(x), rngs=rngs))
            return self.linear2(x)

    model = nnx.view(CNN(rngs=nnx.Rngs(seed)), deterministic=True, use_running_average=True)
    return nnx_model(seed, model, images(seed, 6, 28, 28, 1))


def nnx_mixer(seed):
    """An MLP-Mixer in Flax NNX, written by hand: 2 blocks, whose dense layers mix the 64 patches and then the 64
    channels, with a transposition before and after the first.
    Input 6 x 32 x 32 x 3."""
    from flax import nnx

    class Block(nnx.Module):
        def __init__(self, patches, width, rngs):
            self.norm1, self.norm2 = nnx.LayerNorm(width, rngs=rngs), nnx.LayerNorm(width, rngs=rngs)
            self.tokens1 = nnx.Linear(patches, 2 * patches, rngs=rngs)
            self.tokens2 = nnx.Linear(2 * patches, patches, rngs=rngs)
            self.channels1 = nnx.Linear(width, 4 * width, rngs=rngs)
            self.channels2 = nnx.Linear(4 * width, width, rngs=rngs)

        def __call__(self, x):
            y = jnp.swapaxes(self.norm1(x), 1, 2)
            x = x + jnp.swapaxes(self.tokens2(nnx.gelu(self.tokens1(y))), 1, 2)
            return x + self.channels2(nnx.gelu(self.channels1(self.norm2(x))))

    class Mixer(nnx.Module):
        def __init__(self, *, rngs):
            self.patches = nnx.Conv(3, 64, kernel_size=(4, 4), strides=4, rngs=rngs)
            self.block1, self.block2 = Block(64, 64, rngs), Block(64, 64, rngs)
            self.norm = nnx.LayerNorm(64, rngs=rngs)
            self.head = nnx.Linear(64, 10, rngs=rngs)

        def __call__(self, x):
            x = self.patches(x)
            x = self.block2(self.block1(x.reshape(x.shape[0], -1, x.shape[-1])))
            return self.head(self.norm(x).mean(axis=1))

    return nnx_model(seed, Mixer(rngs=nnx.Rngs(seed)), images(seed, 6, 32, 32, 3))


def nnx_autoencoder(seed):
    """A convolutional autoencoder in Flax NNX, written by hand: strided and transposed convolutions, GroupNorm, SiLU.
    Input 6 x 32 x 32 x 3."""
    from flax import nnx

    class Autoencoder(nnx.Module):
        def __init__(self, *, rngs):
            self.down1 = nnx.Conv(3, 16, kernel_size=(3, 3), strides=2, rngs=rngs)
            self.down2 = nnx.Conv(16, 32, kernel_size=(3, 3), strides=2, rngs=rngs)
            self.up1 = nnx.ConvTranspose(32, 16, kernel_size=(3, 3), strides=(2, 2), rngs=rngs)
            self.up2 = nnx.ConvTranspose(16, 16, kernel_size=(3, 3), strides=(2, 2), rngs=rngs)
            self.norm1, self.norm3 = (nnx.GroupNorm(16, num_groups=4, rngs=rngs) for _ in range(2))
            self.norm2 = nnx.GroupNorm(32, num_groups=8, rngs=rngs)
            self.out = nnx.Conv(16, 3, kernel_size=(1, 1), rngs=rngs)

        def __call__(self, x):
            x = nnx.silu(self.norm2(self.down2(nnx.silu(self.norm1(self.down1(x))))))
            return self.out(nnx.silu(self.up2(nnx.silu(self.norm3(self.up1(x))))))

    return nnx_model(seed, Autoencoder(rngs=nnx.Rngs(seed)), images(seed, 6, 32, 32, 3))


def keras_model(model, inputs):
    """(apply, params, inputs) of a Keras model that runs on the JAX backend."""
    params = [v.value for v in model.trainable_variables], [v.value for v in model.non_trainable_variables]

    def apply(params, *inputs):
        outputs, _ = model.stateless_call(*params, *inputs, training=False)
        return outputs

    return apply, params, inputs


def vary_weights(model, seed, spread=None):
    """Puts the trainable weights of a Keras model through vary. That leaves out BatchNorm's running statistics, which
    settle_batchnorm sets, and the positions of Whisper's encoder."""
    weights = model.trainable_variables
    for variable, value in zip(weights, vary(seed, [w.value for w in weights], spread)):
        variable.assign(value)
    return model


def set_normalization(model):
    """Gives the Normalization layers for RGB images, which subtract 0 and divide by 1 until they are adapted to a
    dataset, the mean and standard deviation of ImageNet's channels."""
    import keras

    for layer in model.layers:
        if isinstance(layer, keras.layers.Normalization):
            layer.adapt_mean.assign([0.485, 0.456, 0.406])
            layer.adapt_variance.assign(np.square([0.229, 0.224, 0.225]))
            layer.finalize_state()  # computes from these the arrays that the layer uses
    return model


def settle_batchnorm(model, x):
    """Sets the running statistics of a randomly initialized Keras model's BatchNorm layers to those of one batch.
    Untrained statistics (mean 0, variance 1) let the differences between the batch rows shrink from layer to layer of a
    deep network until every row gets the same output, which check_golden rejects."""
    import keras

    for layer in model.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.momentum = 0.0  # take the batch's statistics, not a moving average; no effect on inference
    model(x, training=True)
    return model


def keras_cnn(seed, name, batch, size, sample=images, **arguments):
    """A classifier of keras.applications for size x size x 3 images, with random weights, settled BatchNorm statistics
    and no softmax: the softmax of 1000 nearly equal logits is too close to constant to check."""
    import keras

    keras.utils.set_random_seed(seed)
    model = getattr(keras.applications, name)(input_shape=(size, size, 3), weights=None, classifier_activation=None,
                                              **arguments)
    shape = (batch, size, size, 3)
    model = settle_batchnorm(set_normalization(vary_weights(model, seed)), sample(seed + 1, *shape))
    return keras_model(model, (sample(seed, *shape),))


def keras_mobilenet_v2(seed):
    """keras.applications.MobileNetV2(alpha=0.35): depthwise separable convolutions, BatchNorm.
    Input 6 x 96 x 96 x 3; 1.69 M parameters."""
    return keras_cnn(seed, "MobileNetV2", 6, 96, alpha=0.35)


def keras_mobilenet_v3_small(seed):
    """keras.applications.MobileNetV3Small: squeeze-and-excitation, hard swish, and a rescaling of 0..255 images.
    Input 6 x 96 x 96 x 3; 2.55 M parameters."""
    return keras_cnn(seed, "MobileNetV3Small", 6, 96, pixels)


def keras_efficientnet_b0(seed):
    """keras.applications.EfficientNetB0: squeeze-and-excitation, swish, and a rescaling and normalization of 0..255
    images.
    Input 4 x 128 x 128 x 3; 5.33 M parameters."""
    return keras_cnn(seed, "EfficientNetB0", 4, 128, pixels)


def keras_densenet121(seed):
    """keras.applications.DenseNet121: concatenations along the channels, average and max pooling.
    Input 4 x 96 x 96 x 3; 8.06 M parameters."""
    return keras_cnn(seed, "DenseNet121", 4, 96)


def keras_nasnet_mobile(seed):
    """keras.applications.NASNetMobile: cells with many branches, "same" pooling with stride 1.
    Input 4 x 96 x 96 x 3; 5.33 M parameters."""
    return keras_cnn(seed, "NASNetMobile", 4, 96)


def keras_resnet50(seed):
    """keras.applications.ResNet50 at its real size.
    Input 4 x 224 x 224 x 3; 25.6 M parameters."""
    return keras_cnn(seed, "ResNet50", 4, 224)


def kerashub_backbone(seed, name, inputs, spread=5.0, **config):
    """A backbone of KerasHub built from its constructor, with random weights. Its preprocessing and presets are not
    used. KerasHub draws many weights with a standard deviation of 0.02, for widths of 768 and more, and T5's embeddings
    so close to 1 that all tokens are alike. At the widths used here, that makes attention scores nearly equal, and a
    mistake in them hard to notice, so vary spreads these weights."""
    import keras
    import keras_hub

    keras.utils.set_random_seed(seed)
    return keras_model(vary_weights(getattr(keras_hub.models, name)(**config), seed, spread), inputs)


def tokens(seed, batch, length, vocabulary=2000):
    """A batch of random token ids padded on the right with zeros: (padding_mask, token_ids), int32, with 1 for a real
    token in the mask. Row 0 has no padding, the others have length / 2 to length - 1 tokens."""
    rng = np.random.default_rng(seed)
    lengths = np.append(length, rng.integers(length // 2, length, batch - 1))
    mask = (np.arange(length) < lengths[:, None]).astype(np.int32)
    return mask, mask * rng.integers(1, vocabulary, (batch, length), np.int32)


def decoder_inputs(seed, batch, length):
    """The inputs of a KerasHub decoder: random tokens and their padding mask."""
    mask, ids = tokens(seed, batch, length)
    return {"token_ids": ids, "padding_mask": mask}


def segments(mask):
    """Segment ids for tokens with this padding mask: 1 for the real tokens in the second half of each row, else 0."""
    return mask * (np.arange(mask.shape[1]) >= mask.shape[1] // 2).astype(np.int32)


def keras_lstm(seed):
    """A bidirectional LSTM and a GRU over embedded tokens, in Keras. unroll=True writes out the 12 time steps: the
    loop that the layers use otherwise has no lowering to linalg (jax_ops_while).
    Input 6 x 12 tokens; 0.09 M parameters."""
    import keras
    from keras import layers

    keras.utils.set_random_seed(seed)
    model = keras.Sequential([
        keras.Input((12,), dtype="int32"),
        layers.Embedding(2000, 32),
        layers.Bidirectional(layers.LSTM(32, return_sequences=True, unroll=True)),
        layers.GRU(32, unroll=True),
        layers.Dense(8)])
    # Keras draws embeddings from -0.05 to 0.05: without spread, the tokens would hardly differ.
    return keras_model(vary_weights(model, seed, spread=5.0), (tokens(seed, 6, 12)[1],))


def keras_unet(seed):
    """The U-Net with residual connections of the Keras example "Image segmentation with a U-Net-like architecture"
    (https://keras.io/examples/vision/oxford_pets_image_segmentation/), typed in from it with fewer levels and without
    the softmax: separable and transposed convolutions, upsampling, overlapping max pooling.
    Input 4 x 64 x 64 x 3."""
    import keras
    from keras import layers

    keras.utils.set_random_seed(seed)
    inputs = keras.Input((64, 64, 3))
    x = layers.Conv2D(32, 3, strides=2, padding="same")(inputs)
    x = layers.Activation("relu")(layers.BatchNormalization()(x))
    previous = x
    for filters in (64, 128):
        for _ in range(2):
            x = layers.SeparableConv2D(filters, 3, padding="same")(layers.Activation("relu")(x))
            x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(3, strides=2, padding="same")(x)
        previous = x = layers.add([x, layers.Conv2D(filters, 1, strides=2, padding="same")(previous)])
    for filters in (128, 64, 32):
        for _ in range(2):
            x = layers.Conv2DTranspose(filters, 3, padding="same")(layers.Activation("relu")(x))
            x = layers.BatchNormalization()(x)
        x = layers.UpSampling2D(2)(x)
        residual = layers.Conv2D(filters, 1, padding="same")(layers.UpSampling2D(2)(previous))
        previous = x = layers.add([x, residual])
    model = keras.Model(inputs, layers.Conv2D(3, 3, padding="same")(x))
    shape = (4, 64, 64, 3)
    return keras_model(settle_batchnorm(vary_weights(model, seed), images(seed + 1, *shape)), (images(seed, *shape),))


def keras_convlstm(seed):
    """A ConvLSTM2D layer over 4 frames, unrolled, and a convolution, in Keras: a recurrent state that is an image.
    Input 6 x 4 x 16 x 16 x 2."""
    import keras
    from keras import layers

    keras.utils.set_random_seed(seed)
    model = keras.Sequential([
        keras.Input((4, 16, 16, 2)),
        layers.ConvLSTM2D(8, 3, padding="same", unroll=True),
        layers.Conv2D(2, 3, padding="same")])
    return keras_model(vary_weights(model, seed), (images(seed, 6, 4, 16, 16, 2),))


def kh_bert_tiny(seed):
    """KerasHub's BertBackbone with 2 layers of width 128 and 4 heads. Its results are pooled_output (6 x 128) and
    sequence_output (6 x 128 x 128).
    Input 6 x 128 tokens with padding; 0.69 M parameters."""
    mask, ids = tokens(seed, 6, 128)
    inputs = {"token_ids": ids, "segment_ids": segments(mask), "padding_mask": mask}
    return kerashub_backbone(seed, "BertBackbone", inputs, vocabulary_size=2000, num_layers=2, num_heads=4,
                             hidden_dim=128, intermediate_dim=512, max_sequence_length=128)


def kh_gpt2_tiny(seed):
    """KerasHub's GPT2Backbone with 2 layers of width 128 and 4 heads: causal attention.
    Input 6 x 64 tokens with padding; 0.67 M parameters."""
    return kerashub_backbone(seed, "GPT2Backbone", decoder_inputs(seed, 6, 64), vocabulary_size=2000,
                             num_layers=2, num_heads=4, hidden_dim=128, intermediate_dim=512, max_sequence_length=128)


def kh_gemma_tiny(seed):
    """KerasHub's GemmaBackbone with 2 layers of width 128, 4 query heads and 1 key-value head: rotary positions, RMS
    normalization, gated feed-forward layers.
    Input 6 x 64 tokens with padding; 0.44 M parameters."""
    return kerashub_backbone(seed, "GemmaBackbone", decoder_inputs(seed, 6, 64), vocabulary_size=2000,
                             num_layers=2, num_query_heads=4, num_key_value_heads=1, hidden_dim=128,
                             intermediate_dim=256, head_dim=32)


def kh_vit_tiny(seed):
    """KerasHub's ViTBackbone with 4 layers of width 192 and 3 heads: 64 patches and a class token, exact GELU.
    Input 6 x 64 x 64 x 3; 1.83 M parameters."""
    return kerashub_backbone(seed, "ViTBackbone", (images(seed, 6, 64, 64, 3),), image_shape=(64, 64, 3), patch_size=8,
                             num_layers=4, num_heads=3, hidden_dim=192, mlp_dim=768)


def kh_swin_tiny(seed):
    """KerasHub's SwinTransformerBackbone with stages of 2 blocks of width 48 and 96: attention in windows, shifted with
    a roll, and a table of relative positions.
    Input 6 x 56 x 56 x 3."""
    return kerashub_backbone(seed, "SwinTransformerBackbone", (images(seed, 6, 56, 56, 3),), image_shape=(56, 56, 3),
                             embed_dim=48, depths=(2, 2), num_heads=(2, 4), window_size=7)


def kh_t5_tiny(seed):
    """KerasHub's T5Backbone, 2 encoder and 2 decoder layers of width 128: buckets of relative positions,
    cross-attention. Its results are decoder_sequence_output (6 x 16 x 128) and encoder_sequence_output (6 x 32 x 128).
    Input 6 x 32 and 6 x 16 tokens with padding."""
    (mask, ids), (target_mask, target_ids) = tokens(seed, 6, 32), tokens(seed + 1, 6, 16)
    inputs = {"encoder_token_ids": ids, "encoder_padding_mask": mask, "decoder_token_ids": target_ids,
              "decoder_padding_mask": target_mask}
    # With the default spread, rounding errors reach nearly half the tolerance of the tests.
    return kerashub_backbone(seed, "T5Backbone", inputs, spread=2.0, vocabulary_size=2000, num_layers=2, num_heads=4,
                             hidden_dim=128, intermediate_dim=256)


def kh_whisper_tiny(seed):
    """KerasHub's WhisperBackbone, 2 encoder and 2 decoder layers of width 64: one-dimensional convolutions over a
    spectrogram, cross-attention.
    Its results are decoder_sequence_output (6 x 16 x 64) and encoder_sequence_output (6 x 32 x 64).
    Input 6 x 64 x 80 features, and 6 x 16 tokens with padding."""
    mask, ids = tokens(seed, 6, 16)
    inputs = {"encoder_features": images(seed, 6, 64, 80), "decoder_token_ids": ids, "decoder_padding_mask": mask}
    return kerashub_backbone(seed, "WhisperBackbone", inputs, vocabulary_size=2000, num_layers=2, num_heads=4,
                             hidden_dim=64, intermediate_dim=128, max_encoder_sequence_length=64,
                             max_decoder_sequence_length=32)


def kh_llama_tiny(seed):
    """KerasHub's LlamaBackbone with 2 layers of width 128, 4 query heads and 2 key-value heads, each used by two query
    heads: rotary positions, RMS normalization, SwiGLU.
    Input 6 x 64 tokens with padding."""
    return kerashub_backbone(seed, "LlamaBackbone", decoder_inputs(seed, 6, 64), vocabulary_size=2000,
                             num_layers=2, num_query_heads=4, num_key_value_heads=2, hidden_dim=128,
                             intermediate_dim=256)


def kh_bloom_tiny(seed):
    """KerasHub's BloomBackbone with 2 layers of width 128 and 4 heads: ALiBi, a penalty on the attention scores that
    grows with the distance.
    Input 6 x 64 tokens with padding."""
    return kerashub_backbone(seed, "BloomBackbone", decoder_inputs(seed, 6, 64), vocabulary_size=2000,
                             num_layers=2, num_heads=4, hidden_dim=128, intermediate_dim=512)


def kh_mixtral_tiny(seed):
    """KerasHub's MixtralBackbone with 2 layers of width 64: each token goes to 2 of 4 experts, which lax.top_k picks.
    Input 6 x 32 tokens with padding."""
    return kerashub_backbone(seed, "MixtralBackbone", decoder_inputs(seed, 6, 32), vocabulary_size=2000,
                             num_layers=2, num_query_heads=4, num_key_value_heads=2, hidden_dim=64,
                             intermediate_dim=128, num_experts=4, top_k=2)


def kh_fnet_tiny(seed):
    """KerasHub's FNetBackbone with 2 layers of width 64: a Fourier transform in the place of attention.
    Input 6 x 32 tokens."""
    mask, ids = tokens(seed, 6, 32)
    return kerashub_backbone(seed, "FNetBackbone", {"token_ids": ids, "segment_ids": segments(mask)},
                             vocabulary_size=2000, num_layers=2, hidden_dim=64, intermediate_dim=128,
                             max_sequence_length=64)


def kh_mit_tiny(seed):
    """KerasHub's MiTBackbone (the encoder of SegFormer) with two stages of one block, of width 32 and 64: overlapping
    patches, attention to keys and values of a lower resolution, depthwise convolutions between the dense layers.
    Input 6 x 64 x 64 x 3."""
    return kerashub_backbone(seed, "MiTBackbone", (images(seed, 6, 64, 64, 3),), image_shape=(64, 64, 3),
                             hidden_dims=[32, 64], num_layers=2, layerwise_depths=[1, 1], layerwise_num_heads=[1, 2],
                             layerwise_sr_ratios=[4, 2], max_drop_path_rate=0.0, layerwise_patch_sizes=[7, 3],
                             layerwise_strides=[4, 2])


def function(f, *inputs):
    """(apply, params, inputs) of a function whose weights, if it has any, are constants inside of it."""
    return lambda params, *xs: f(*xs), (), inputs


def jax_ops_pool(seed):
    """Max and average pooling with lax.reduce_window. Input 6 x 8 x 8 x 4."""
    window = (1, 2, 2, 1), (1, 2, 2, 1), "VALID"
    return function(lambda x: (jax.lax.reduce_window(x, -jnp.inf, jax.lax.max, *window),
                               jax.lax.reduce_window(x, 0.0, jax.lax.add, *window) / 4), images(seed, 6, 8, 8, 4))


def jax_ops_cumsum(seed):
    """Running sums along each dimension of a matrix. Input 6 x 8."""
    return function(lambda x: (jnp.cumsum(x, axis=0), jnp.cumsum(x, axis=1)), images(seed, 6, 8))


def jax_ops_grouped_conv(seed):
    """Convolutions with feature_group_count: in 2 groups, and depthwise with 2 outputs per channel.
    Input 6 x 8 x 8 x 4."""
    def conv(x, kernel, groups):
        return jax.lax.conv_general_dilated(x, kernel, (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC"),
                                            feature_group_count=groups)

    grouped, depthwise = images(seed + 1, 3, 3, 2, 8), images(seed + 2, 3, 3, 1, 8)
    return function(lambda x: (conv(x, grouped, 2), conv(x, depthwise, 4)), images(seed, 6, 8, 8, 4))


def jax_ops_einsum(seed):
    """Matrix products with one and with two batch dimensions. Inputs 6 x 4 x 8, 6 x 8 x 4, 6 x 2 x 4 x 8 and
    6 x 2 x 5 x 8."""
    return function(lambda a, b, c, d: (jnp.einsum("bij,bjk->bik", a, b), jnp.einsum("bhij,bhkj->bhik", c, d)),
                    images(seed, 6, 4, 8), images(seed + 1, 6, 8, 4), images(seed + 2, 6, 2, 4, 8),
                    images(seed + 3, 6, 2, 5, 8))


def jax_ops_gather(seed):
    """jnp.take of rows, as embedding layers do; the index -1 is the last row. Inputs 10 x 8 and 6 indices."""
    return function(lambda x, i: jnp.take(x, i, axis=0), images(seed, 10, 8), np.array([7, 0, 3, -1, 3, 1], np.int32))


def jax_ops_conv_1d_3d(seed):
    """Convolutions over one and over three dimensions, and max pooling over three.
    Inputs 6 x 16 x 4 and 6 x 6 x 6 x 6 x 2."""
    kernel1, kernel3 = images(seed + 1, 3, 4, 8), images(seed + 2, 3, 3, 3, 2, 4)
    return function(lambda x, y: (
        jax.lax.conv_general_dilated(x, kernel1, (2,), "SAME", dimension_numbers=("NWC", "WIO", "NWC")),
        jax.lax.conv_general_dilated(y, kernel3, (1, 1, 1), "VALID", dimension_numbers=("NDHWC", "DHWIO", "NDHWC")),
        jax.lax.reduce_window(y, -jnp.inf, jax.lax.max, (1, 2, 2, 2, 1), (1, 2, 2, 2, 1), "VALID")),
        images(seed, 6, 16, 4), images(seed + 3, 6, 6, 6, 6, 2))


def jax_ops_conv_dilated(seed):
    """A transposed convolution with stride 2, and a convolution with a dilated kernel. Input 6 x 8 x 8 x 4."""
    layout = ("NHWC", "HWIO", "NHWC")
    up, wide = images(seed + 1, 3, 3, 4, 8), images(seed + 2, 3, 3, 4, 8)
    return function(lambda x: (jax.lax.conv_transpose(x, up, (2, 2), "SAME", dimension_numbers=layout),
                               jax.lax.conv_general_dilated(x, wide, (1, 1), "SAME", rhs_dilation=(2, 2),
                                                            dimension_numbers=layout)), images(seed, 6, 8, 8, 4))


def jax_ops_reduce(seed):
    """Reductions other than sums: argmax, max, product, variance, any. Input 6 x 8."""
    return function(lambda x: (jnp.argmax(x, axis=1), jnp.max(x, axis=0), jnp.prod(x, axis=1), jnp.var(x, axis=1),
                               jnp.any(x > 1, axis=0)), images(seed, 6, 8))


def jax_ops_slice(seed):
    """Slices whose offset is an input (dynamic_slice, dynamic_update_slice), a reversal, a rotation, and padding
    between the rows. The first offset is too large and is reduced until the slice fits. Inputs 6 x 8 and 2 offsets."""
    return function(lambda x, i: (jax.lax.dynamic_slice(x, (i[0], i[1]), (4, 3)),
                                  jax.lax.dynamic_update_slice(x, 2 * x[:2, :3], (i[0], i[1])),
                                  jnp.flip(x, axis=0), jnp.roll(x, 1, axis=0),
                                  jax.lax.pad(x, 0.0, ((0, 1, 1), (0, 2, 0)))),
                    images(seed, 6, 8), np.array([5, 4], np.int32))


def jax_ops_integer(seed):
    """Integer division and remainder with mixed signs, shifts, and a bitwise operation. Inputs 6 x 8, twice."""
    rng = np.random.default_rng(seed)
    a, b = rng.integers(-100, 100, (6, 8), np.int32), rng.integers(1, 10, (6, 8), np.int32)
    b = b * rng.choice(np.array([-1, 1], np.int32), (6, 8))
    return function(lambda a, b: (a // b, a % b, (a << 3) ^ (a >> 1)), a, b)


def jax_ops_resize(seed):
    """jax.image.resize to twice the size, bilinear and nearest. Input 6 x 8 x 8 x 4."""
    return function(lambda x: (jax.image.resize(x, (6, 16, 16, 4), "bilinear"),
                               jax.image.resize(x, (6, 16, 16, 4), "nearest")), images(seed, 6, 8, 8, 4))


def jax_ops_select(seed):
    """Elementwise choices and rounding: where, clip, sign, floor, round (halves to even), isfinite, comparisons.
    Input 6 x 8."""
    return function(lambda x: (jnp.where(x > 0, x, -2 * x), jnp.clip(x, -0.5, 0.5) + jnp.sign(x),
                               jnp.floor(3 * x) + jnp.round(5 * x), jnp.isfinite(1 / jnp.floor(x)),
                               (x > 0) & (x < 1), jnp.round(jnp.floor(4 * x) / 2)), images(seed, 6, 8))


def jax_ops_math(seed):
    """Functions of the math dialect and those JAX or CHLO decomposes: sin, atan2, log1p, expm1, cbrt, lgamma, asinh.
    Input 6 x 8."""
    return function(lambda x: (jnp.sin(x) + jnp.cos(2 * x), jnp.arctan2(x, x[:, ::-1]),
                               jnp.log1p(x * x) + jnp.expm1(x / 4), jnp.cbrt(x), jax.lax.lgamma(x),
                               jnp.arcsinh(x)), images(seed, 6, 8))


def jax_ops_cummax(seed):
    """lax.cummax down the rows and lax.cumprod along them: running reductions other than a sum. Input 6 x 8."""
    return function(lambda x: (jax.lax.cummax(x, axis=0), jax.lax.cumprod(x, axis=1)), images(seed, 6, 8))


def jax_ops_softmax(seed):
    """softmax over the rows, and logsumexp along them: exponentials after the subtraction of a maximum. Input 6 x 8."""
    return function(lambda x: (jax.nn.softmax(x, axis=0), jax.nn.logsumexp(x, axis=1)), images(seed, 6, 8))


def jax_ops_concat(seed):
    """Joining, splitting and repeating: concatenate, split, tile, repeat, tril. Input 6 x 8."""
    return function(lambda x: (jnp.concatenate([x, 2 * x[:3], -x[::2]], axis=0), jnp.split(x, 2, axis=1)[1],
                               jnp.tile(x, (1, 2)), jnp.repeat(x, 3, axis=1), jnp.tril(x)), images(seed, 6, 8))


def jax_ops_int8(seed):
    """The product of int8 matrices with an int32 result, as quantized models have it. Input 6 x 8."""
    rng = np.random.default_rng(seed)
    weight = rng.integers(-128, 128, (8, 16), np.int8)
    return function(lambda x: jnp.matmul(x, weight, preferred_element_type=jnp.int32),
                    rng.integers(-128, 128, (6, 8), np.int8))


def jax_ops_bfloat16(seed):
    """A dense layer computed in bfloat16 between float32 inputs and outputs. Input 6 x 8."""
    weight = jnp.asarray(images(seed + 1, 8, 16), jnp.bfloat16)
    return function(lambda x: jax.nn.relu(x.astype(jnp.bfloat16) @ weight).astype(jnp.float32), images(seed, 6, 8))


def jax_ops_cond(seed):
    """lax.cond on an input. Inputs 6 x 8 and a bool."""
    return function(lambda x, flag: jax.lax.cond(flag[0], lambda x: 2 * x, lambda x: x - 1, x), images(seed, 6, 8),
                    np.array([True]))


def jax_ops_random(seed):
    """jax.random.uniform with keys made from an input: the unsigned arithmetic of the Threefry generator.
    Input 6 seeds."""
    return function(jax.vmap(lambda i: jax.random.uniform(jax.random.key(i, impl="threefry2x32"), (8,))),
                    np.arange(seed + 1, seed + 7, dtype=np.int32))


def jax_ops_fft(seed):
    """The magnitudes of jnp.fft.rfft of each row. Input 6 x 8."""
    return function(lambda x: jnp.abs(jnp.fft.rfft(x)), images(seed, 6, 8))


def jax_ops_scatter(seed):
    """x.at[i].add(u): adds rows at given indices, one of them twice. Inputs 6 x 8, 4 indices and 4 x 8."""
    return function(lambda x, i, u: x.at[i].add(u), images(seed, 6, 8), np.array([4, 0, 2, 4], np.int32),
                    images(seed + 1, 4, 8))


def jax_ops_topk(seed):
    """The values of lax.top_k. Input 6 x 8."""
    return function(lambda x: jax.lax.top_k(x, 2)[0], images(seed, 6, 8))


def jax_ops_sort(seed):
    """jnp.sort of each row. Input 6 x 8."""
    return function(lambda x: jnp.sort(x, axis=-1), images(seed, 6, 8))


def jax_ops_while(seed):
    """lax.fori_loop: a dense layer applied three times. Input 6 x 8."""
    weight = images(seed + 1, 8, 8) / np.float32(np.sqrt(8))
    return function(lambda x: jax.lax.fori_loop(0, 3, lambda i, h: jnp.tanh(h @ weight), x), images(seed, 6, 8))


MODELS = {
    "jax_mlp": jax_mlp,
    "nnx_cnn": nnx_cnn,
    "nnx_mixer": nnx_mixer,
    "nnx_autoencoder": nnx_autoencoder,
    "keras_mobilenet_v2": keras_mobilenet_v2,
    "keras_mobilenet_v3_small": keras_mobilenet_v3_small,
    "keras_efficientnet_b0": keras_efficientnet_b0,
    "keras_densenet121": keras_densenet121,
    "keras_nasnet_mobile": keras_nasnet_mobile,
    "keras_resnet50": keras_resnet50,
    "keras_lstm": keras_lstm,
    "keras_unet": keras_unet,
    "keras_convlstm": keras_convlstm,
    "kh_bert_tiny": kh_bert_tiny,
    "kh_gpt2_tiny": kh_gpt2_tiny,
    "kh_gemma_tiny": kh_gemma_tiny,
    "kh_vit_tiny": kh_vit_tiny,
    "kh_swin_tiny": kh_swin_tiny,
    "kh_t5_tiny": kh_t5_tiny,
    "kh_whisper_tiny": kh_whisper_tiny,
    "kh_llama_tiny": kh_llama_tiny,
    "kh_bloom_tiny": kh_bloom_tiny,
    "kh_mit_tiny": kh_mit_tiny,
    "kh_mixtral_tiny": kh_mixtral_tiny,
    "kh_fnet_tiny": kh_fnet_tiny,
    "jax_ops_pool": jax_ops_pool,
    "jax_ops_cumsum": jax_ops_cumsum,
    "jax_ops_grouped_conv": jax_ops_grouped_conv,
    "jax_ops_einsum": jax_ops_einsum,
    "jax_ops_gather": jax_ops_gather,
    "jax_ops_conv_1d_3d": jax_ops_conv_1d_3d,
    "jax_ops_conv_dilated": jax_ops_conv_dilated,
    "jax_ops_reduce": jax_ops_reduce,
    "jax_ops_slice": jax_ops_slice,
    "jax_ops_integer": jax_ops_integer,
    "jax_ops_resize": jax_ops_resize,
    "jax_ops_select": jax_ops_select,
    "jax_ops_math": jax_ops_math,
    "jax_ops_cummax": jax_ops_cummax,
    "jax_ops_softmax": jax_ops_softmax,
    "jax_ops_concat": jax_ops_concat,
    "jax_ops_int8": jax_ops_int8,
    "jax_ops_bfloat16": jax_ops_bfloat16,
    "jax_ops_cond": jax_ops_cond,
    "jax_ops_random": jax_ops_random,
    "jax_ops_fft": jax_ops_fft,
    "jax_ops_scatter": jax_ops_scatter,
    "jax_ops_topk": jax_ops_topk,
    "jax_ops_sort": jax_ops_sort,
    "jax_ops_while": jax_ops_while,
}
