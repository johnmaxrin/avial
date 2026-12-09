#!/usr/bin/env python3
"""Export random-weight batch-5 resnet18 to $DHIR_MODEL_CACHE (skip if cache matches script SHA-256)."""
import argparse, hashlib, pathlib

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
out = pathlib.Path(ap.parse_args().out); out.mkdir(parents=True, exist_ok=True)

script_hash = hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
cache_key = out / ".cache_key"
artifacts = (out / "resnet18.mlir", out / "resnet18.x.bin", out / "resnet18.expected.bin")
if cache_key.exists() and all(p.exists() for p in artifacts):
    if cache_key.read_text().splitlines()[:1] == [script_hash]:
        raise SystemExit(0)

# Only needed when regenerating; the cache-hit path above must not require torch.
import torch, torchvision
from torch_mlir import fx

torch.manual_seed(0)
model = torchvision.models.resnet18(weights=None).eval()   # MODEL
x = torch.randn(5, 3, 64, 64)                              # MODEL
with torch.no_grad():
    y = model(x)
module = fx.export_and_import(model, x, output_type="linalg-on-tensors", func_name="resnet18")  # MODEL

(out / "resnet18.mlir").write_text(module.operation.get_asm())
x.numpy().tofile(out / "resnet18.x.bin")
y.numpy().tofile(out / "resnet18.expected.bin")
cache_key.write_text(f"{script_hash}\ntorch={torch.__version__} torchvision={torchvision.__version__}\n")
