#!/usr/bin/env python3
"""Export random-weight resnet18 (torchvision) to linalg-on-tensors + input/expected. Skips if already cached.
Weights are embedded as constants, so the .mlir is large -- it lives in $DHIR_MODEL_CACHE, not the repo.
To try another model, change the three lines marked MODEL (and the driver's shapes)."""
import argparse, pathlib

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
out = pathlib.Path(ap.parse_args().out); out.mkdir(parents=True, exist_ok=True)
if (out / "resnet18.mlir").exists():
    raise SystemExit(0)

# only needed when regenerating; the cache-hit path above must not require torch
import torch, torchvision
from torch_mlir import fx

torch.manual_seed(0)
model = torchvision.models.resnet18(weights=None).eval()   # MODEL
x = torch.randn(1, 3, 64, 64)                              # MODEL
with torch.no_grad():
    y = model(x)
module = fx.export_and_import(model, x, output_type="linalg-on-tensors", func_name="resnet18")  # MODEL

(out / "resnet18.mlir").write_text(module.operation.get_asm())
x.numpy().tofile(out / "resnet18.x.bin")
y.numpy().tofile(out / "resnet18.expected.bin")
