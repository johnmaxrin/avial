"""PyTorch models that export.py knows by name.

Each entry builds a model in eval mode and its example inputs. Weights and
inputs are random but seeded, so an export is reproducible.
"""
import torch
import torch.nn as nn


def checks(**declared):
    """Decorator of a builder whose outputs need other checks than the defaults:
      rtol, atol  tolerances of the float outputs (default: emit_driver.RTOL and ATOL, 1e-4)
      margins     for integer outputs derived from floats (argmax, argmin or topk indices), which are compared
                  exactly: {output index: {"scores": ..., "margin": ..., "dim": ..., "largest": ...}}. The export
                  fails unless each row's winners are ahead by more than margin (artifacts.check_margin). scores is
                  what the indices were taken from: the index of a float output, or a function of the model and
                  its inputs that computes it."""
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


def argmax_head():
    # Two outputs, the second int64; batch 6 like mlp. The input is drawn before
    # the weights: with mlp's draw order every row's largest logit is class 4,
    # and a constant output could not tell right indices from stale ones.
    x = torch.randn(6, 8)
    return ArgmaxHead(), (x,)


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
    norms = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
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

    shape = (batch, 3, 224, 224)
    return settle_batchnorm(torchvision.models.resnet18(weights=None), *shape), (torch.randn(shape),)


def mobilenet_v2():
    """torchvision mobilenet_v2(weights=None): inverted residuals, that is depthwise convolutions between 1 x
    1 convolutions, and ReLU6.
    Input 6 x 3 x 224 x 224; 3.50 M parameters, 1.80 G multiply-adds per batch."""
    import torchvision

    shape = (6, 3, 224, 224)
    return settle_batchnorm(torchvision.models.mobilenet_v2(weights=None), *shape), (torch.randn(shape),)


def mobilenet_v3_small():
    """torchvision mobilenet_v3_small(weights=None): depthwise convolutions with 3 x 3 and 5 x 5 kernels,
    squeeze-and-excitation (global average pooling, 1 x 1 convolutions, broadcast product), hardswish,
    hardsigmoid.
    Input 6 x 3 x 224 x 224; 2.54 M parameters, 0.34 G multiply-adds per batch."""
    import torchvision

    shape = (6, 3, 224, 224)
    return settle_batchnorm(torchvision.models.mobilenet_v3_small(weights=None), *shape), (torch.randn(shape),)


def efficientnet_b0(batch=6):
    """torchvision efficientnet_b0(weights=None): a long graph (81
    convolutions) of depthwise convolutions, SiLU,
    squeeze-and-excitation with sigmoid. Stochastic depth and dropout do nothing in eval mode.
    Input 6 x 3 x 224 x 224; 5.29 M parameters, 2.31 G multiply-adds per batch."""
    import torchvision

    shape = (batch, 3, 224, 224)
    return settle_batchnorm(torchvision.models.efficientnet_b0(weights=None), *shape), (torch.randn(shape),)


def regnet_x_400mf():
    """torchvision regnet_x_400mf(weights=None): grouped convolutions (groups of 16 channels, neither 1 nor
    depthwise).
    Input 6 x 3 x 224 x 224; 5.50 M parameters, 2.48 G multiply-adds per batch."""
    import torchvision

    shape = (6, 3, 224, 224)
    return settle_batchnorm(torchvision.models.regnet_x_400mf(weights=None), *shape), (torch.randn(shape),)


def lraspp_mbv3():
    """torchvision lraspp_mobilenet_v3_large(weights=None, num_classes=8), a segmentation model: dilated
    depthwise convolutions, two branches of different resolution, bilinear upsampling, an output per pixel.
    weights_backbone=None matters: the default downloads weights.
    Input 6 x 3 x 128 x 128, output 6 x 8 x 128 x 128; 3.22 M parameters, 0.75 G multiply-adds per batch."""
    from torchvision.models import segmentation

    shape = (6, 3, 128, 128)
    model = segmentation.lraspp_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=8)
    return SegmentationOut(settle_batchnorm(model, *shape)), (torch.randn(shape),)


def deeplabv3_mbv3():
    """torchvision deeplabv3_mobilenet_v3_large(weights=None, num_classes=8, aux_loss=False), a segmentation
    model: atrous spatial pyramid pooling (parallel convolutions with dilations 12, 24 and 36, and a global
    pooling branch upsampled from 1 x 1), concatenated over channels; bilinear upsampling.
    weights_backbone=None as in lraspp_mbv3.
    Input 6 x 3 x 128 x 128, output 6 x 8 x 128 x 128; 11.02 M parameters, 3.69 G multiply-adds per batch."""
    from torchvision.models import segmentation

    shape = (6, 3, 128, 128)
    model = segmentation.deeplabv3_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=8,
                                                      aux_loss=False)
    return SegmentationOut(settle_batchnorm(model, *shape)), (torch.randn(shape),)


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

    shape = (8, 3, 224, 224)
    return settle_batchnorm(torchvision.models.resnet50(weights=None), *shape), (torch.randn(shape),)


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
    mask), relative position bias looked up in a table, patch merging.
    Input 4 x 3 x 224 x 224; 28.29 M parameters, 17.96 G multiply-adds per batch."""
    import torchvision

    return torchvision.models.swin_t(weights=None), (torch.randn(4, 3, 224, 224),)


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
    "resnet18_224_b32": lambda: resnet18_224(32),
    "efficientnet_b0_b24": lambda: efficientnet_b0(24),
}


def build(name, seed=0):
    """Returns (model, inputs) for a model of MODELS."""
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; known: {', '.join(MODELS)}")
    torch.manual_seed(seed)
    model, inputs = MODELS[name]()
    return model.eval(), inputs


def run(name, seed=0):
    """Returns (model, inputs, outputs) for a model of MODELS, outputs as a tuple."""
    model, inputs = build(name, seed)
    with torch.no_grad():
        outputs = model(*inputs)
    return model, inputs, outputs if isinstance(outputs, tuple) else (outputs,)


def declared_checks(name, model, inputs, outputs):
    """The checks a model of MODELS declares (see checks), as keyword arguments of artifacts.write."""
    declared = dict(getattr(MODELS[name], "checks", {}))
    margins = {}
    for j, margin in declared.pop("margins", {}).items():
        scores = margin["scores"]
        with torch.no_grad():
            scores = outputs[scores] if isinstance(scores, int) else scores(model, *inputs)
        margins[j] = {**margin, "scores": scores.numpy()}
    return {**declared, "margins": margins}
