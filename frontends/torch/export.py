#!/usr/bin/env python3
"""Export a PyTorch model to tensor-level MLIR with torch-mlir, plus golden I/O.

  export.py --model mlp --out DIR

writes into DIR, for a model NAME:
  NAME.mlir            the model (entry function @NAME)
  NAME.in<i>.bin       input i, raw little-endian, row-major
  NAME.expected<j>.bin what PyTorch computes for output j
  NAME.json            entry function, input and output shapes and types, versions

An export is skipped when DIR already holds one made by the same scripts,
arguments and package versions, without importing torch. The golden outputs
are checked to be informative, so that a test comparing against them can fail:
finite, and spread out and with batch rows that differ by much more than the
driver's tolerance (artifacts.check_golden).
"""
import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import artifacts  # noqa: E402

OUTPUT_TYPES = ("linalg-on-tensors",)  # DHIR takes linalg, not the TOSA or StableHLO torch-mlir can also write
PACKAGES = ("torch", "torchvision", "torch-mlir")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a name from models.py")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--output-type", default="linalg-on-tensors", choices=OUTPUT_TYPES,
                    help="torch-mlir backend: linalg-on-tensors, the only one DHIR can compile")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    name, out = args.model, args.out
    scripts = (HERE / "export.py", HERE / "models.py", HERE.parent / "common" / "artifacts.py")
    key = artifacts.cache_key(scripts, name, args.output_type, args.seed, packages=PACKAGES)
    if artifacts.is_current(out, name, key):
        return

    sys.path.insert(0, str(HERE))
    import torch
    from torch_mlir import fx
    import models

    if name not in models.MODELS:
        sys.exit(f"export.py: error: unknown model {name!r}; known: {', '.join(models.MODELS)}")
    model, inputs, outputs = models.run(name, args.seed)
    module = fx.export_and_import(model, *inputs, output_type=args.output_type, func_name=name)
    out.mkdir(parents=True, exist_ok=True)
    try:
        artifacts.write(out, name, module.operation.get_asm(), [x.numpy() for x in inputs],
                        [y.numpy() for y in outputs], key, frontend="torch",
                        output_type=args.output_type, seed=args.seed, torch=torch.__version__,
                        **models.declared_checks(name, model, inputs, outputs))
    except ValueError as e:
        sys.exit(f"export.py: error: {e}")


if __name__ == "__main__":
    main()
