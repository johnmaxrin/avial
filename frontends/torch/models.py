"""PyTorch models that export.py knows by name.

Each entry builds a model in eval mode and its example inputs. Weights and
inputs are random but seeded, so an export is reproducible.
"""
import inspect
import os

import torch
import torch.nn as nn


def checks(**declared):
    """Decorator of a builder whose outputs need other checks than the defaults:
      rtol, atol  tolerances of the float outputs (default: emit_driver.RTOL and ATOL, 1e-4)
      margins     for integer outputs derived from floats (argmax, argmin or topk indices), which are compared
                  exactly: {output index: {"scores": ..., "margin": ..., "dim": ..., "largest": ...}}. The export
                  fails unless each row's winners are ahead by more than margin (artifacts.check_margin). scores is
                  what the indices were taken from: the index of a float output, or a function of the model and
                  its inputs that computes it. declared_checks requires one for every such output."""
    if unknown := sorted(set(declared) - {"rtol", "atol", "margins"}):
        raise TypeError(f"checks() has no {', '.join(unknown)}")

    def declare(builder):
        builder.checks = declared
        return builder
    return declare


class MLP(nn.Module):
    def __init__(self, d=8, h=16):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d, h), nn.Linear(h, d)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


class ArgmaxHead(nn.Module):
    """The MLP, then the index of each row's largest logit."""

    def __init__(self):
        super().__init__()
        self.mlp = MLP()

    def forward(self, x):
        logits = self.mlp(x)
        return logits, torch.argmax(logits, dim=1)


class MaxDim(nn.Module):
    """Each row's largest value and its index."""

    def forward(self, x):
        values, indices = torch.max(x, dim=1)
        return values, indices


class TransformerBlock(nn.Module):
    """Pre-LN block: embedding, 4-head self-attention, GELU MLP."""

    def __init__(self, d=64, heads=4, vocab=100):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, ids):
        x = self.emb(ids)
        y = self.ln1(x)
        a, _ = self.attn(y, y, y, need_weights=False)
        x = x + a
        y = self.ln2(x)
        return x + self.fc2(nn.functional.gelu(self.fc1(y)))


def mlp():
    # Batch 6 is not divisible by 4 ranks.
    return MLP(), (torch.randn(6, 8),)


@checks(margins={1: {"scores": 0, "margin": 1e-3, "dim": 1}})
def argmax_head():
    # Two outputs, the second int64; batch 6 like mlp. The input is drawn before
    # the weights: with mlp's draw order every row's largest logit is class 4,
    # and a constant output could not tell right indices from stale ones.
    x = torch.randn(6, 8)
    return ArgmaxHead(), (x,)


@checks(margins={1: {"scores": lambda model, x: x, "margin": 1e-3, "dim": 1}})
def max_dim():
    return MaxDim(), (torch.randn(6, 8),)


def resnet18():
    import torchvision

    return torchvision.models.resnet18(weights=None), (torch.randn(5, 3, 64, 64),)


def transformer_block():
    return TransformerBlock(), (torch.randint(0, 100, (2, 16)),)


def settle_batchnorm(model, *shape):
    """Sets the running statistics of a randomly initialized CNN's BatchNorm layers to those of two seeded random
    batches. Untrained statistics (mean 0, variance 1) let the activations of a deep network shrink from layer
    to layer until every batch row gets the same output, which check_golden rejects."""
    norms = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    momenta = [m.momentum for m in norms]
    for m in norms:
        m.momentum = None  # average over the passes
    model.train()
    with torch.no_grad():
        for _ in range(2):
            model(torch.randn(*shape))
    for m, momentum in zip(norms, momenta):
        m.momentum = momentum
    return model


def settled(model, *shape):
    """The model after settle_batchnorm, and its input, a random batch of the same shape."""
    return settle_batchnorm(model, *shape), (torch.randn(shape),)


class SegmentationOut(nn.Module):
    """A torchvision segmentation model, which returns a dict, reduced to its "out" entry."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)["out"]


class NormZoo(nn.Module):
    """Convolutions, each followed by another kind of normalization."""

    def __init__(self, c=16, size=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(),
            nn.Conv2d(c, c, 3, padding=1), nn.GroupNorm(4, c), nn.ReLU(),
            nn.Conv2d(c, c, 3, stride=2, padding=1), nn.InstanceNorm2d(c, affine=True), nn.ReLU(),
            nn.Conv2d(c, c, 3, padding=1), nn.LayerNorm([c, size, size]), nn.ReLU(),
            nn.Conv2d(c, c, 3, padding=1), nn.RMSNorm([c, size, size]))

    def forward(self, x):
        return self.net(x)


class UpBlock(nn.Module):
    """Doubles the resolution with a transposed convolution, then joins the skip connection."""

    def __init__(self, c_in, c_skip, c_out):
        super().__init__()
        self.up = nn.ConvTranspose2d(c_in, c_out, 2, stride=2)
        self.conv = nn.Conv2d(c_out + c_skip, c_out, 3, padding=1)

    def forward(self, x, skip):
        return torch.relu(self.conv(torch.cat([self.up(x), skip], dim=1)))


class ConvTransposeDecoder(nn.Module):
    """A small U-Net: three stride-2 convolutions down, three transposed convolutions up, skip connections."""

    def __init__(self, w=16, classes=4):
        super().__init__()
        self.down1 = nn.Conv2d(3, w, 3, stride=2, padding=1)
        self.down2 = nn.Conv2d(w, 2 * w, 3, stride=2, padding=1)
        self.down3 = nn.Conv2d(2 * w, 4 * w, 3, stride=2, padding=1)
        self.up1 = UpBlock(4 * w, 2 * w, 2 * w)
        self.up2 = UpBlock(2 * w, w, w)
        self.up3 = UpBlock(w, 3, w)
        self.head = nn.Conv2d(w, classes, 1)

    def forward(self, x):
        d1 = torch.relu(self.down1(x))
        d2 = torch.relu(self.down2(d1))
        d3 = torch.relu(self.down3(d2))
        return self.head(self.up3(self.up2(self.up1(d3, d2), d1), x))


def resnet18_224(batch=6):
    """torchvision resnet18(weights=None) at its real input size: plain strided and padded convolutions,
    BatchNorm, max and average pooling, residual additions. tier 3's resnet18 has 64 x 64 inputs.
    Input 6 x 3 x 224 x 224; 11.69 M parameters, 10.88 G multiply-adds per batch."""
    import torchvision

    return settled(torchvision.models.resnet18(weights=None), batch, 3, 224, 224)


def mobilenet_v2():
    """torchvision mobilenet_v2(weights=None): inverted residuals, that is depthwise convolutions between 1 x
    1 convolutions, and ReLU6.
    Input 6 x 3 x 224 x 224; 3.50 M parameters, 1.80 G multiply-adds per batch."""
    import torchvision

    return settled(torchvision.models.mobilenet_v2(weights=None), 6, 3, 224, 224)


def mobilenet_v3_small():
    """torchvision mobilenet_v3_small(weights=None): depthwise convolutions with 3 x 3 and 5 x 5 kernels,
    squeeze-and-excitation (global average pooling, 1 x 1 convolutions, broadcast product), hardswish,
    hardsigmoid.
    Input 6 x 3 x 224 x 224; 2.54 M parameters, 0.34 G multiply-adds per batch."""
    import torchvision

    return settled(torchvision.models.mobilenet_v3_small(weights=None), 6, 3, 224, 224)


def efficientnet_b0(batch=6):
    """torchvision efficientnet_b0(weights=None): a long graph (81
    convolutions) of depthwise convolutions, SiLU,
    squeeze-and-excitation with sigmoid. Stochastic depth and dropout do nothing in eval mode.
    Input 6 x 3 x 224 x 224; 5.29 M parameters, 2.31 G multiply-adds per batch."""
    import torchvision

    return settled(torchvision.models.efficientnet_b0(weights=None), batch, 3, 224, 224)


def regnet_x_400mf():
    """torchvision regnet_x_400mf(weights=None): grouped convolutions (groups of 16 channels, neither 1 nor
    depthwise).
    Input 6 x 3 x 224 x 224; 5.50 M parameters, 2.48 G multiply-adds per batch."""
    import torchvision

    return settled(torchvision.models.regnet_x_400mf(weights=None), 6, 3, 224, 224)


def lraspp_mbv3():
    """torchvision lraspp_mobilenet_v3_large(weights=None, num_classes=8), a segmentation model: dilated
    depthwise convolutions, two branches of different resolution, bilinear upsampling, an output per pixel.
    weights_backbone=None matters: the default downloads weights.
    Input 6 x 3 x 128 x 128, output 6 x 8 x 128 x 128; 3.22 M parameters, 0.75 G multiply-adds per batch."""
    from torchvision.models import segmentation

    model = segmentation.lraspp_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=8)
    return settled(SegmentationOut(model), 6, 3, 128, 128)


def deeplabv3_mbv3():
    """torchvision deeplabv3_mobilenet_v3_large(weights=None, num_classes=8, aux_loss=False), a segmentation
    model: atrous spatial pyramid pooling (parallel convolutions with dilations 12, 24 and 36, and a global
    pooling branch upsampled from 1 x 1), concatenated over channels; bilinear upsampling.
    weights_backbone=None as in lraspp_mbv3.
    Input 6 x 3 x 128 x 128, output 6 x 8 x 128 x 128; 11.02 M parameters, 3.69 G multiply-adds per batch."""
    from torchvision.models import segmentation

    model = segmentation.deeplabv3_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=8,
                                                      aux_loss=False)
    return settled(SegmentationOut(model), 6, 3, 128, 128)


def convnext_small_cfg():
    """torchvision ConvNeXt with a small configuration (three stages of two blocks, 48, 96 and 192 channels):
    7 x 7 depthwise convolutions, LayerNorm over the channels of NCHW tensors (by permuting them), GELU, layer
    scale. layer_scale is 1, not the default 1e-6, with which untrained blocks would contribute less than the
    tolerance.
    Input 6 x 3 x 64 x 64; 0.93 M parameters, 0.20 G multiply-adds per batch."""
    from torchvision.models.convnext import CNBlockConfig, ConvNeXt

    blocks = [CNBlockConfig(48, 96, 2), CNBlockConfig(96, 192, 2), CNBlockConfig(192, None, 2)]
    return ConvNeXt(blocks, layer_scale=1.0, num_classes=100), (torch.randn(6, 3, 64, 64),)


def vit_tiny():
    """torchvision VisionTransformer, small (64 x 64 images, patches of 8, 6 layers, 3 heads, width 192):
    patch embedding by convolution, a class token concatenated to the sequence, self-attention over 65 tokens,
    GELU. The head's weight is drawn again: torchvision initializes it to zero, so every output would be zero.
    Input 12 x 3 x 64 x 64; 2.74 M parameters, 2.10 G multiply-adds per batch."""
    from torchvision.models import VisionTransformer

    model = VisionTransformer(image_size=64, patch_size=8, num_layers=6, num_heads=3, hidden_dim=192,
                              mlp_dim=768, num_classes=100)
    nn.init.trunc_normal_(model.heads.head.weight, std=0.02)
    return model, (torch.randn(12, 3, 64, 64),)


def norm_zoo():
    """torch.nn layers: a small CNN with another normalization after each convolution: BatchNorm2d (eval),
    GroupNorm(4, C), InstanceNorm2d(affine=True), and LayerNorm and RMSNorm over [C, H, W].
    Input 6 x 3 x 32 x 32, output 6 x 16 x 16 x 16; 22 K parameters, 27 M multiply-adds per batch."""
    return settle_batchnorm(NormZoo(), 6, 3, 32, 32), (torch.randn(6, 3, 32, 32),)


def convt_decoder():
    """A small U-Net written by hand, since torchvision has none (its segmentation models upsample by
    interpolation): three stride-2 convolutions down, three ConvTranspose2d(kernel 2, stride 2) up, each
    concatenated with a skip connection over channels.
    Input 6 x 3 x 128 x 128, output 6 x 4 x 128 x 128; 61 K parameters, 0.62 G multiply-adds per batch."""
    return ConvTransposeDecoder(), (torch.randn(6, 3, 128, 128),)


def mlp_wide(batch=96):
    """torch.nn layers: Linear(1024, 4096), ReLU, Linear(4096, 1024). Large matrix products, with weights that
    every rank needs whole. The smaller batches are for the batch-by-rank matrix (tests/linalg/models/matrix).
    Input batch x 1024, 96 rows by default; 8.39 M parameters, 0.81 G multiply-adds for 96 rows."""
    return MLP(1024, 4096), (torch.randn(batch, 1024),)


def resnet50_224():
    """torchvision resnet50(weights=None), real size: bottleneck blocks, 1 x 1 convolutions with up to 2048
    channels.
    Input 8 x 3 x 224 x 224; 25.56 M parameters, 32.71 G multiply-adds per batch."""
    import torchvision

    return settled(torchvision.models.resnet50(weights=None), 8, 3, 224, 224)


def vit_b16_224():
    """torchvision vit_b_16(weights=None), real size: 12 layers of self-attention over 197 tokens, width 768.
    The head's weight is drawn again, as in vit_tiny.
    Input 4 x 3 x 224 x 224; 86.57 M parameters, 70.24 G multiply-adds per batch (torchvision's 17.56 G per image)."""
    import torchvision

    model = torchvision.models.vit_b_16(weights=None)
    nn.init.trunc_normal_(model.heads.head.weight, std=0.02)
    return model, (torch.randn(4, 3, 224, 224),)


def convnext_tiny():
    """torchvision convnext_tiny(weights=None), real size: 18 blocks. layer_scale is 1 for the reason given in
    convnext_small_cfg.
    Input 4 x 3 x 224 x 224; 28.59 M parameters, 17.82 G multiply-adds per batch."""
    import torchvision

    return torchvision.models.convnext_tiny(weights=None, layer_scale=1.0), (torch.randn(4, 3, 224, 224),)


def swin_t():
    """torchvision swin_t(weights=None), real size: attention in shifted windows (torch.roll, an attention
    mask), relative position bias looked up in a table, patch merging. The tables and the head's weight are drawn again
    with a standard deviation of 1: with torchvision's 0.02 the bias of swin_small_cfg, the small version, moved the
    output by less than the tolerance.
    Input 4 x 3 x 224 x 224; 28.29 M parameters, 17.96 G multiply-adds per batch."""
    import torchvision

    model = redraw(torchvision.models.swin_t(weights=None), 1.0, "relative_position_bias_table", "head.weight")
    return model, (torch.randn(4, 3, 224, 224),)


def swin_small_cfg():
    """torchvision SwinTransformer with a small configuration (two stages of two blocks, windows of 4 x 4 patches): the
    shifted windows, attention mask and relative position bias of swin_t, with its weights drawn again as there. The
    output then moves by over 100 times the tolerance if the bias or the mask is left out.
    Input 6 x 3 x 64 x 64, output 6 x 100; 0.31 M parameters."""
    from torchvision.models import SwinTransformer

    model = SwinTransformer(patch_size=[4, 4], embed_dim=48, depths=[2, 2], num_heads=[2, 4], window_size=[4, 4],
                            num_classes=100)
    return redraw(model, 1.0, "relative_position_bias_table", "head.weight"), (torch.randn(6, 3, 64, 64),)


class ModelFields(nn.Module):
    """A Hugging Face model, which takes its inputs by name and returns a ModelOutput, as one that takes them in the
    order of names and returns the named fields as a tuple. The forward methods of transformers take any keyword without
    a word, so a name that is not a parameter is an error here."""

    def __init__(self, model, names, fields):
        super().__init__()
        if unknown := sorted(set(names) - set(inspect.signature(model.forward).parameters)):
            raise TypeError(f"{type(model).__name__}.forward has no {', '.join(unknown)}")
        self.model, self.names, self.fields = model, names, fields

    def forward(self, *inputs):
        out = self.model(**dict(zip(self.names, inputs, strict=True)))
        return tuple(out[field] for field in self.fields)


def by_name(model, fields, **inputs):
    """model as a ModelFields that returns the named fields, and its example inputs, given by name."""
    return ModelFields(model, tuple(inputs), fields), tuple(inputs.values())


class NextToken(nn.Module):
    """The logits of a Hugging Face language model, and the index of the largest one at the last position: the next
    token, for rows without padding at the end."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
        return logits, torch.argmax(logits[:, -1], dim=-1)


next_token_checks = checks(margins={1: {"scores": lambda model, *inputs: model(*inputs)[0][:, -1], "margin": 1e-3}})


def transformers():
    """The transformers package, told not to look for anything on the Hugging Face Hub: the models are made from their
    configurations, with random weights."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    import transformers

    return transformers


def config(cls, attention="eager", **fields):
    """cls(**fields), without a key-value cache if the class has that field, and with the attention written out as
    matrix products and a softmax (eager) or as one scaled_dot_product_attention (sdpa). A transformers configuration
    keeps an unknown argument without a word, so a misspelled one is an error here."""
    known = cls().to_dict()
    if "use_cache" in known:
        fields["use_cache"] = False
    if unknown := sorted(set(fields) - set(known)):
        raise TypeError(f"{cls.__name__} has no {', '.join(unknown)}")
    return cls(attn_implementation=attention, **fields)


def token_ids(vocab, *shape):
    """Random token ids, without 0, 1 and 2, which are padding, start and end tokens in some of the models."""
    return torch.randint(3, vocab, shape)


def padding_mask(batch, length):
    """An attention mask that leaves out the last 0, 8 or 16 tokens of a row."""
    lengths = length - 8 * (torch.arange(batch) % 3)
    return (torch.arange(length) < lengths[:, None]).long()


def bert_tiny():
    """transformers BertModel, small (4 layers, 8 heads, width 256): an encoder with learned positions, LayerNorm
    after each residual, GELU, and a tanh pooler over the first token. The attention mask, an input, leaves out the
    padding at the end of some rows.
    Inputs 6 x 128 token ids and mask, outputs 6 x 128 x 256 and 6 x 256; 3.77 M parameters."""
    hf = transformers()
    model = hf.BertModel(config(hf.BertConfig, vocab_size=2000, hidden_size=256, num_hidden_layers=4,
                                num_attention_heads=8, intermediate_size=1024, max_position_embeddings=128))
    return by_name(model, ("last_hidden_state", "pooler_output"), input_ids=token_ids(2000, 6, 128),
                   attention_mask=padding_mask(6, 128))


@next_token_checks
def gpt2_tiny():
    """transformers GPT2LMHeadModel, small (4 layers, 4 heads, width 256): causal attention, the tanh approximation of
    GELU, an output layer that shares the embedding's weight. The second output is the next token, an argmax over the
    logits of the last position.
    Inputs 6 x 64 token ids and mask (all ones), outputs 6 x 64 x 2000 and 6; 3.70 M parameters."""
    hf = transformers()
    model = hf.GPT2LMHeadModel(config(hf.GPT2Config, vocab_size=2000, n_positions=128, n_embd=256, n_layer=4,
                                      n_head=4, bos_token_id=1, eos_token_id=2))
    return NextToken(model), (token_ids(2000, 6, 64), torch.ones(6, 64, dtype=torch.long))


def llama(cls, config_cls, mask, **fields):
    """A small decoder of the Llama family with its inputs, 6 x 64 token ids and an attention mask."""
    model = cls(config(config_cls, vocab_size=2000, hidden_size=256, intermediate_size=688,
                       num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=128,
                       **fields))
    return by_name(model, ("logits",), input_ids=token_ids(2000, 6, 64), attention_mask=mask)


def llama_tiny(attention="eager"):
    """transformers LlamaForCausalLM, small (2 layers, 8 heads that share 2 key-value heads, width 256): rotary
    positions, RMSNorm, a gated SiLU MLP.
    Inputs 6 x 64 token ids and mask (all ones), output 6 x 64 x 2000; 2.41 M parameters."""
    hf = transformers()
    return llama(hf.LlamaForCausalLM, hf.LlamaConfig, torch.ones(6, 64, dtype=torch.long), attention=attention)


def bart_tiny():
    """transformers BartForConditionalGeneration, small (2 + 2 layers, 4 heads, width 128): an encoder and a decoder
    with causal and cross attention, learned positions, LayerNorm after each residual.
    Inputs 6 x 32 and 6 x 16 token ids, output 6 x 16 x 1000; 1.07 M parameters."""
    hf = transformers()
    model = hf.BartForConditionalGeneration(config(
        hf.BartConfig, vocab_size=1000, d_model=128, encoder_layers=2, decoder_layers=2, encoder_attention_heads=4,
        decoder_attention_heads=4, encoder_ffn_dim=512, decoder_ffn_dim=512, max_position_embeddings=64))
    return by_name(model, ("logits",), input_ids=token_ids(1000, 6, 32), decoder_input_ids=token_ids(1000, 6, 16))


def t5_tiny():
    """transformers T5ForConditionalGeneration, small (2 + 2 layers, 4 heads, width 128): an encoder and a decoder
    whose attention adds a bias looked up by the bucketed distance of two tokens, RMSNorm, ReLU.
    Inputs 6 x 32 and 6 x 16 token ids, output 6 x 16 x 1000; 0.79 M parameters."""
    hf = transformers()
    model = hf.T5ForConditionalGeneration(config(
        hf.T5Config, vocab_size=1000, d_model=128, d_kv=32, d_ff=256, num_layers=2, num_heads=4))
    return by_name(model, ("logits",), input_ids=token_ids(1000, 6, 32), decoder_input_ids=token_ids(1000, 6, 16))


def bloom_tiny():
    """transformers BloomForCausalLM, small (2 layers, 4 heads, width 128): attention scores with a bias that grows
    with the distance of two tokens (ALiBi), queries, keys and values from one linear layer. Without an attention
    mask: the model turns one into positions with a cumulative sum.
    Input 6 x 64 token ids, output 6 x 64 x 2000; 0.65 M parameters."""
    hf = transformers()
    model = hf.BloomForCausalLM(config(hf.BloomConfig, vocab_size=2000, hidden_size=128, n_layer=2, n_head=4))
    return by_name(model, ("logits",), input_ids=token_ids(2000, 6, 64))


def qwen3_tiny():
    """transformers Qwen3ForCausalLM with the sizes of llama_tiny: Llama's layers, and an RMSNorm over each head's
    queries and keys. head_dim is 256 / 8; its default is 128 whatever the width. The attention mask leaves out the
    padding at the end of some rows, on top of the later tokens.
    Inputs 6 x 64 token ids and mask, output 6 x 64 x 2000; 2.41 M parameters."""
    hf = transformers()
    return llama(hf.Qwen3ForCausalLM, hf.Qwen3Config, padding_mask(6, 64), head_dim=32)


def whisper_tiny_enc():
    """The encoder of transformers WhisperModel, small (2 layers, 4 heads, width 128): two 1-d convolutions over a
    spectrogram, the second with stride 2, fixed sinusoidal positions, self-attention.
    Input 4 x 80 x 400, output 4 x 200 x 128; 0.50 M parameters."""
    hf = transformers()
    from transformers.models.whisper.modeling_whisper import WhisperEncoder

    model = WhisperEncoder(config(hf.WhisperConfig, d_model=128, encoder_layers=2, encoder_attention_heads=4,
                                  encoder_ffn_dim=512, num_mel_bins=80, max_source_positions=200))
    return by_name(model, ("last_hidden_state",), input_features=torch.randn(4, 80, 400))


def wav2vec2_tiny():
    """transformers Wav2Vec2Model, small (2 layers, 4 heads, width 128): three strided 1-d convolutions over the
    waveform, the first with GroupNorm, a grouped convolution with weight normalization for the positions,
    self-attention.
    Input 4 x 4000, output 4 x 199 x 128; 0.32 M parameters."""
    hf = transformers()
    model = hf.Wav2Vec2Model(config(
        hf.Wav2Vec2Config, hidden_size=128, num_hidden_layers=2, num_attention_heads=4, intermediate_size=256,
        conv_dim=(64, 64, 64), conv_kernel=(10, 3, 3), conv_stride=(5, 2, 2), num_conv_pos_embeddings=16))
    return by_name(model, ("last_hidden_state",), input_values=torch.randn(4, 4000))


def bert_base():
    """transformers BertModel(BertConfig()), real size: 12 layers, 12 heads, width 768.
    Inputs 4 x 128 token ids and mask, outputs 4 x 128 x 768 and 4 x 768; 109.48 M parameters."""
    hf = transformers()
    return by_name(hf.BertModel(config(hf.BertConfig)), ("last_hidden_state", "pooler_output"),
                   input_ids=token_ids(30522, 4, 128), attention_mask=padding_mask(4, 128))


@next_token_checks
def gpt2_small():
    """transformers GPT2LMHeadModel(GPT2Config()), real size: 12 layers, 12 heads, width 768; outputs as gpt2_tiny.
    Inputs 2 x 128 token ids and mask (all ones), outputs 2 x 128 x 50257 and 2; 124.44 M parameters."""
    hf = transformers()
    return NextToken(hf.GPT2LMHeadModel(config(hf.GPT2Config))), (token_ids(50257, 2, 128),
                                                                  torch.ones(2, 128, dtype=torch.long))


def timm_model(name, **kwargs):
    """A model of the timm package with random weights and 100 classes."""
    import timm

    return timm.create_model(name, pretrained=False, num_classes=100, **kwargs)


def ending_in(model, suffixes):
    """The parameters whose names end in one of suffixes. A suffix that fits none, say after the library has renamed a
    layer, is an error: the model would keep the initial values that fill and redraw are there to replace."""
    names = [name for name, _ in model.named_parameters()]
    if unmatched := [suffix for suffix in suffixes if not any(name.endswith(suffix) for name in names)]:
        raise ValueError(f"no parameter's name ends in {', '.join(unmatched)}")
    return [p for name, p in model.named_parameters() if name.endswith(suffixes)]


def fill(model, value, *suffixes):
    """Sets the parameters whose names end in one of suffixes to value. Some models start with layer scales near zero,
    or with zero weights in the last BatchNorm of a residual branch, so that an untrained block adds less than the
    tolerance and a test would say nothing about it."""
    for p in ending_in(model, suffixes):
        nn.init.constant_(p, value)
    return model


def redraw(model, std, *suffixes):
    """Draws the parameters whose names end in one of suffixes again, from a normal distribution cut off at 2: for
    initial values that are zero, or so small that a wrong result would stay within the tolerance."""
    for p in ending_in(model, suffixes):
        nn.init.trunc_normal_(p, std=std)
    return model


def deit_tiny_distilled():
    """timm deit_tiny_distilled_patch16_224 with 112 x 112 images: 12 layers of self-attention over 49 patches, a class
    token and a distillation token; the output is the mean of the two tokens' heads.
    Input 6 x 3 x 112 x 112, output 6 x 100; 5.54 M parameters, 1.74 G multiply-adds per batch."""
    return timm_model("deit_tiny_distilled_patch16_224", img_size=112), (torch.randn(6, 3, 112, 112),)


def mobilevit_xxs():
    """timm mobilevit_xxs: inverted residuals, and transformer layers over the pixels of a feature map cut into patches
    (reshapes and transposes between the two). With zero_init_last=False the last BatchNorm weights of a residual branch
    start at 1, not at 0.
    Input 6 x 3 x 128 x 128, output 6 x 100; 0.98 M parameters, 0.52 G multiply-adds per batch."""
    model = timm_model("mobilevit_xxs", zero_init_last=False)
    return settled(model, 6, 3, 128, 128)


def levit_128s():
    """timm levit_128s: convolutions, then attention with BatchNorm1d and hardswish instead of LayerNorm and GELU; a
    learned bias, looked up in a table by the offset of two positions, is added to the attention scores. The biases
    start at zero, with which a wrong lookup would not show, so they are drawn again (with biases of zero the output
    moves by 0.02, the tolerance is 3e-4). The BatchNorm weights that start at zero are 0.1: with 1, PyTorch's own
    output moves by up to 13 when the input changes by one part in a million.
    Input 4 x 3 x 224 x 224, output 4 x 100; 7.08 M parameters, 1.22 G multiply-adds per batch."""
    model = redraw(timm_model("levit_128s"), 0.02, "attention_biases")
    fill(model, 0.1, "attn.proj.ln.bn.weight", "mlp.ln2.bn.weight")
    return settled(model, 4, 3, 224, 224)


def mixer_s16():
    """timm mixer_s16_224 with 112 x 112 images: 8 layers, each with an MLP over the patches (between two transposes)
    and one over the channels. The head's weight is drawn again: timm initializes it to zero.
    Input 6 x 3 x 112 x 112, output 6 x 100; 17.46 M parameters, 5.67 G multiply-adds per batch."""
    model = redraw(timm_model("mixer_s16_224", img_size=112), 0.02, "head.weight")
    return model, (torch.randn(6, 3, 112, 112),)


def poolformer_s12():
    """timm poolformer_s12: transformer blocks with 3 x 3 average pooling (padding left out of the average) in place of
    attention, GroupNorm with one group, GELU. The layer scales are 1, not 1e-5.
    Input 6 x 3 x 112 x 112, output 6 x 100; 11.45 M parameters, 2.85 G multiply-adds per batch."""
    model = fill(timm_model("poolformer_s12"), 1.0, "layer_scale1.scale", "layer_scale2.scale")
    return model, (torch.randn(6, 3, 112, 112),)


def ghostnet_100():
    """timm ghostnet_100: half of a layer's channels come from a cheap depthwise convolution of the other half and are
    concatenated to it; squeeze-and-excitation.
    Input 6 x 3 x 128 x 128, output 6 x 100; 4.03 M parameters, 0.29 G multiply-adds per batch."""
    return settled(timm_model("ghostnet_100"), 6, 3, 128, 128)


def hrnet_w18_small():
    """timm hrnet_w18_small: up to four branches of different resolutions side by side, added to each other after
    strided convolutions (down) and nearest-neighbour upsampling by 2, 4 and 8 (up).
    Input 6 x 3 x 128 x 128, output 6 x 100; 11.34 M parameters, 3.14 G multiply-adds per batch."""
    return settled(timm_model("hrnet_w18_small"), 6, 3, 128, 128)


def dla34():
    """timm dla34 (deep layer aggregation): residual blocks whose outputs are concatenated over channels in trees.
    Input 6 x 3 x 128 x 128, output 6 x 100; 15.28 M parameters, 5.99 G multiply-adds per batch."""
    return settled(timm_model("dla34"), 6, 3, 128, 128)


def efficientvit_b0():
    """timm efficientvit_b0 (the MIT model): linear attention, that is ReLU features and two matrix products divided by
    a sum instead of a softmax, over tokens of several scales made by grouped convolutions.
    Input 6 x 3 x 128 x 128, output 6 x 100; 2.26 M parameters, 0.20 G multiply-adds per batch."""
    return settled(timm_model("efficientvit_b0"), 6, 3, 128, 128)


def fastvit_t8():
    """timm fastvit_t8 in its inference form: timm's reparameterize_model folds the parallel branches of the training
    form, and their BatchNorm statistics, into single convolutions, most of them depthwise, 3 x 3 or 7 x 7. The 7 x 7
    depthwise convolutions of the MLPs keep their BatchNorm. The layer scales are 1, not 1e-5.
    Input 6 x 3 x 128 x 128, output 6 x 100; 3.30 M parameters, 1.03 G multiply-adds per batch."""
    import timm

    shape = (6, 3, 128, 128)
    model = settle_batchnorm(timm_model("fastvit_t8", layer_scale_init_value=1.0), *shape)
    return timm.models.reparameterize_model(model.eval()), (torch.randn(shape),)


class FixedPositions(nn.Module):
    """The value of a position code for one shape, computed once with the weights it has now: wrap it after they are
    set."""

    def __init__(self, encoding, shape):
        super().__init__()
        with torch.no_grad():
            self.register_buffer("code", encoding(shape))

    def forward(self, shape):
        return self.code


def edgenext_xx_small():
    """timm edgenext_xx_small: blocks with one depthwise convolution, whose kernel grows from 3 to 9 with the stage, and
    in the last three stages a block that sends its channels in chunks through a chain of 3 x 3 depthwise convolutions,
    then does attention between channels instead of positions. The layer scales are 1, not 1e-6. The position code of
    the second stage is a constant: the model would compute it from the shape of its input in every pass, with
    cumulative sums, which do not compile yet (cumsum is an unsupported entry of models.toml).
    Input 6 x 3 x 128 x 128, output 6 x 100; 1.17 M parameters, 0.39 G multiply-adds per batch."""
    model = timm_model("edgenext_xx_small", ls_init_value=1.0)
    block = model.stages[1].blocks[-1]
    block.pos_embd = FixedPositions(block.pos_embd, (6, 16, 16))
    return model, (torch.randn(6, 3, 128, 128),)


def swin_tiny_timm():
    """timm swin_tiny_patch4_window7_224, real size: the network of swin_t in timm's version, with the same weights
    drawn again.
    Input 4 x 3 x 224 x 224, output 4 x 100; 27.60 M parameters, 17.96 G multiply-adds per batch."""
    model = redraw(timm_model("swin_tiny_patch4_window7_224"), 1.0, "relative_position_bias_table", "head.fc.weight")
    return model, (torch.randn(4, 3, 224, 224),)


def squeezenet1_1():
    """torchvision squeezenet1_1(weights=None): 1 x 1 and 3 x 3 convolutions side by side, concatenated over channels;
    no normalization; the classifier is a convolution and a global average.
    Input 6 x 3 x 224 x 224; 1.24 M parameters, 2.10 G multiply-adds per batch."""
    import torchvision

    return torchvision.models.squeezenet1_1(weights=None), (torch.randn(6, 3, 224, 224),)


def shufflenet_v2_x0_5():
    """torchvision shufflenet_v2_x0_5(weights=None): the channels are split in two, one half goes through depthwise
    convolutions, and both are concatenated and interleaved by a reshape and a transpose.
    Input 6 x 3 x 224 x 224; 1.37 M parameters, 0.24 G multiply-adds per batch."""
    import torchvision

    return settled(torchvision.models.shufflenet_v2_x0_5(weights=None), 6, 3, 224, 224)


def densenet121():
    """torchvision densenet121(weights=None): each of 58 layers reads the concatenation of the outputs of all earlier
    ones in its block; average pooling between the blocks.
    Input 4 x 3 x 128 x 128; 7.98 M parameters, 3.71 G multiply-adds per batch."""
    import torchvision

    return settled(torchvision.models.densenet121(weights=None), 4, 3, 128, 128)


def googlenet():
    """torchvision googlenet(weights=None, aux_logits=False, init_weights=True): four parallel branches per block,
    concatenated over channels, and max pooling with ceil_mode, whose last window reaches past the edge.
    Input 6 x 3 x 128 x 128; 6.62 M parameters, 2.94 G multiply-adds per batch."""
    import torchvision

    model = torchvision.models.googlenet(weights=None, aux_logits=False, init_weights=True)
    return settled(model, 6, 3, 128, 128)


def mnasnet0_5():
    """torchvision mnasnet0_5(weights=None): inverted residuals with 3 x 3 and 5 x 5 depthwise convolutions and ReLU.
    Input 6 x 3 x 224 x 224; 2.22 M parameters, 0.63 G multiply-adds per batch."""
    import torchvision

    return settled(torchvision.models.mnasnet0_5(weights=None), 6, 3, 224, 224)


def mc3_18():
    """torchvision video.mc3_18(weights=None): a ResNet over clips, with 3-d convolutions (3 x 3 x 3 in the first
    stage, 1 x 3 x 3 after it) and BatchNorm3d, so its tensors have five dimensions.
    Input 4 x 3 x 8 x 64 x 64 (8 frames); 11.70 M parameters, 28.31 G multiply-adds per batch."""
    from torchvision.models import video

    return settled(video.mc3_18(weights=None), 4, 3, 8, 64, 64)


class SSDLiteBody(nn.Module):
    """The backbone and the head of a torchvision SSD: four box offsets and the class scores of every anchor."""

    def __init__(self, ssd):
        super().__init__()
        self.backbone, self.head = ssd.backbone, ssd.head

    def forward(self, x):
        out = self.head(list(self.backbone(x).values()))
        return out["bbox_regression"], out["cls_logits"]


def ssdlite_body():
    """torchvision ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None), a detector, without its anchors
    and post-processing: feature maps of six resolutions, from 20 x 20 to 1 x 1, whose predictions are concatenated.
    Input 4 x 3 x 320 x 320, outputs 4 x 3234 x 4 and 4 x 3234 x 91; 3.44 M parameters, 2.33 G multiply-adds per
    batch."""
    from torchvision.models import detection

    model = SSDLiteBody(detection.ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None))
    return settled(model, 4, 3, 320, 320)


def r3d_18():
    """torchvision video.r3d_18(weights=None), real size: a ResNet with 3 x 3 x 3 convolutions.
    Input 2 x 3 x 16 x 112 x 112 (16 frames); 33.37 M parameters, 81.39 G multiply-adds per batch."""
    from torchvision.models import video

    return settled(video.r3d_18(weights=None), 2, 3, 16, 112, 112)


def maxvit_t():
    """torchvision maxvit_t(weights=None), real size: inverted residuals, then attention within windows and across a
    grid of them, with a relative position bias as in swin_t. Its tables and the last layer's weight are drawn again
    as there.
    Input 2 x 3 x 224 x 224; 30.92 M parameters, 11.12 G multiply-adds per batch."""
    import torchvision

    model = torchvision.models.maxvit_t(weights=None)
    return settled(redraw(model, 1.0, "relative_position_bias_table", "classifier.5.weight"), 2, 3, 224, 224)


def inception_v3():
    """torchvision inception_v3(weights=None, aux_logits=False, init_weights=True), real size: parallel branches with
    convolutions factored into 1 x 7 and 7 x 1, average pooling with padding.
    Input 2 x 3 x 299 x 299; 23.83 M parameters, 11.43 G multiply-adds per batch."""
    import torchvision

    model = torchvision.models.inception_v3(weights=None, aux_logits=False, init_weights=True)
    return settled(model, 2, 3, 299, 299)


class Reductions(nn.Module):
    """Reductions of a batch of matrices over rows, columns or both, one over the batch, and a comparison."""

    def forward(self, x):
        return (x.sum(dim=2), x.mean(dim=(1, 2)), x.var(dim=2), x.amax(dim=1), x.argmin(dim=2),
                torch.logsumexp(x, dim=1), torch.linalg.vector_norm(x, dim=2), x.sum(dim=0), x > 0)


@checks(margins={4: {"scores": lambda model, x: x, "margin": 1e-3, "dim": 2, "largest": False}})
def reductions():
    """torch reductions, by hand: sum, mean, var, amax, argmin, logsumexp and the 2-norm over the inner dimensions, a
    sum over the batch, which the ranks have to add up, and a bool output (x > 0).
    Input 6 x 12 x 16, nine outputs; no parameters."""
    return Reductions(), (torch.randn(6, 12, 16),)


class Lambda(nn.Module):
    """A function as a module."""

    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, *inputs):
        return self.function(*inputs)


# One torch op each, by hand: ops that torch-mlir lowers to its tm_tensor dialect, which DHIR does not read, and not to
# linalg. They are unsupported entries of models.toml.

@checks(margins={1: {"scores": lambda model, x: x, "margin": 1e-4, "dim": 1}})
def topk():
    """torch.topk: the 3 largest of each row's 16 values, and their indices."""
    return Lambda(lambda x: tuple(torch.topk(x, 3, dim=1))), (torch.randn(6, 16),)


@checks(margins={1: {"scores": lambda model, x: x, "margin": 1e-4, "dim": 1, "largest": False}})
def sort():
    """torch.sort of each row of 6 x 16 values: the values and their indices."""
    return Lambda(lambda x: tuple(torch.sort(x, dim=1))), (torch.randn(6, 16),)


def cumsum():
    """torch.cumsum along each row of 6 x 16 values."""
    return Lambda(lambda x: torch.cumsum(x, dim=1)), (torch.randn(6, 16),)


def scatter_add():
    """Tensor.scatter_add: each row's 16 values added into 8 bins, chosen by a second input."""
    return (Lambda(lambda x, bins: torch.zeros(6, 8).scatter_add(1, bins, x)),
            (torch.randn(6, 16), torch.randint(0, 8, (6, 16))))


def index_put():
    """Tensor.index_put: 3 of the 6 rows of a matrix replaced, chosen by a second input."""
    return (Lambda(lambda x, rows, values: x.index_put((rows,), values)),
            (torch.randn(6, 16), torch.randperm(6)[:3], torch.randn(3, 16)))


class Recurrent(nn.Module):
    """A recurrent layer's output at every step, without its last state."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x):
        return self.layer(x)[0]


def gru():
    """torch.nn.GRU, one layer: 32 steps that each depend on the one before.
    Input 12 x 32 x 256, output 12 x 32 x 256; 0.39 M parameters."""
    return Recurrent(nn.GRU(256, 256, batch_first=True)), (torch.randn(12, 32, 256),)


def lstm():
    """torch.nn.LSTM, one layer: as gru, with a second state.
    Input 12 x 32 x 256, output 12 x 32 x 256; 0.53 M parameters."""
    return Recurrent(nn.LSTM(256, 256, batch_first=True)), (torch.randn(12, 32, 256),)


MODELS = {
    "mlp": mlp,
    "argmax_head": argmax_head,
    "max_dim": max_dim,
    "resnet18": resnet18,
    "transformer_block": transformer_block,
    "resnet18_224": resnet18_224,
    "mobilenet_v2": mobilenet_v2,
    "mobilenet_v3_small": mobilenet_v3_small,
    "efficientnet_b0": efficientnet_b0,
    "regnet_x_400mf": regnet_x_400mf,
    "lraspp_mbv3": lraspp_mbv3,
    "deeplabv3_mbv3": deeplabv3_mbv3,
    "convnext_small_cfg": convnext_small_cfg,
    "vit_tiny": vit_tiny,
    "norm_zoo": norm_zoo,
    "convt_decoder": convt_decoder,
    "mlp_wide": mlp_wide,
    "mlp_wide_b12": lambda: mlp_wide(12),
    "mlp_wide_b10": lambda: mlp_wide(10),
    "mlp_wide_b2": lambda: mlp_wide(2),
    "mlp_wide_b1": lambda: mlp_wide(1),
    "resnet50_224": resnet50_224,
    "vit_b16_224": vit_b16_224,
    "convnext_tiny": convnext_tiny,
    "swin_t": swin_t,
    "swin_small_cfg": swin_small_cfg,
    "resnet18_224_b32": lambda: resnet18_224(32),
    "efficientnet_b0_b24": lambda: efficientnet_b0(24),
    "bert_tiny": bert_tiny,
    "gpt2_tiny": gpt2_tiny,
    "llama_tiny": llama_tiny,
    "llama_tiny_sdpa": lambda: llama_tiny("sdpa"),
    "bart_tiny": bart_tiny,
    "t5_tiny": t5_tiny,
    "bloom_tiny": bloom_tiny,
    "qwen3_tiny": qwen3_tiny,
    "whisper_tiny_enc": whisper_tiny_enc,
    "wav2vec2_tiny": wav2vec2_tiny,
    "bert_base": bert_base,
    "gpt2_small": gpt2_small,
    "deit_tiny_distilled": deit_tiny_distilled,
    "mobilevit_xxs": mobilevit_xxs,
    "levit_128s": levit_128s,
    "mixer_s16": mixer_s16,
    "poolformer_s12": poolformer_s12,
    "ghostnet_100": ghostnet_100,
    "hrnet_w18_small": hrnet_w18_small,
    "dla34": dla34,
    "efficientvit_b0": efficientvit_b0,
    "fastvit_t8": fastvit_t8,
    "edgenext_xx_small": edgenext_xx_small,
    "swin_tiny_timm": swin_tiny_timm,
    "squeezenet1_1": squeezenet1_1,
    "shufflenet_v2_x0_5": shufflenet_v2_x0_5,
    "densenet121": densenet121,
    "googlenet": googlenet,
    "mnasnet0_5": mnasnet0_5,
    "mc3_18": mc3_18,
    "ssdlite_body": ssdlite_body,
    "r3d_18": r3d_18,
    "maxvit_t": maxvit_t,
    "inception_v3": inception_v3,
    "reductions": reductions,
    "topk": topk,
    "sort": sort,
    "cumsum": cumsum,
    "scatter_add": scatter_add,
    "index_put": index_put,
    "gru": gru,
    "lstm": lstm,
}


def persist_buffers(model):
    """Makes every buffer of the model part of its state_dict. torch-mlir's importer looks for buffers only there, and
    fails with "Could not find state mapping for buffer" on one registered with persistent=False, as the positions and
    rotary frequencies of the Hugging Face models are."""
    for module in model.modules():
        for name, buffer in module.named_buffers(recurse=False):
            module.register_buffer(name, buffer)
    return model


def build(name, seed=0):
    """Returns (model, inputs) for a model of MODELS."""
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; known: {', '.join(MODELS)}")
    torch.manual_seed(seed)
    model, inputs = MODELS[name]()
    return persist_buffers(model.eval()), inputs


def run(name, seed=0):
    """Returns (model, inputs, outputs) for a model of MODELS, outputs as a tuple."""
    model, inputs = build(name, seed)
    with torch.no_grad():
        outputs = model(*inputs)
    return model, inputs, outputs if isinstance(outputs, tuple) else (outputs,)


def declared_checks(name, model, inputs, outputs):
    """The checks a model of MODELS declares (see checks), as keyword arguments of artifacts.write. Raises if an integer
    output has no margin: a lambda in MODELS, for one, does not carry the checks of the builder it calls."""
    declared = dict(getattr(MODELS[name], "checks", {}))
    for j, y in enumerate(outputs):
        if not (y.is_floating_point() or y.dtype == torch.bool or j in declared.get("margins", {})):
            raise ValueError(f"{name}: output {j} is {y.dtype} and has no margin: declare one with checks()")
    margins = {}
    for j, margin in declared.pop("margins", {}).items():
        scores = margin["scores"]
        with torch.no_grad():
            scores = outputs[scores] if isinstance(scores, int) else scores(model, *inputs)
        margins[j] = {**margin, "scores": scores.numpy()}
    return {**declared, "margins": margins}
