#!/usr/bin/env python3
"""Writes mlp.mlir, mlp.x.bin, mlp.expected.bin into --out. Run by mlp.test on every lit run (needs torch + torch-mlir)."""
import argparse, pathlib
import torch
import torch.nn as nn
from torch_mlir import fx

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
out = pathlib.Path(ap.parse_args().out); out.mkdir(parents=True, exist_ok=True)
B, D, H = 6, 8, 16  # batch 6 is not divisible by np=4

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(D, H), nn.Linear(H, D)
    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))  # relu (not gelu) so no erf/libm needed yet

torch.manual_seed(0)
model = MLP().eval()
x = torch.randn(B, D)
with torch.no_grad():
    y = model(x)

module = fx.export_and_import(model, x, output_type="linalg-on-tensors", func_name="mlp")

(out / "mlp.mlir").write_text(module.operation.get_asm())
x.numpy().tofile(out / "mlp.x.bin")
y.numpy().tofile(out / "mlp.expected.bin")
