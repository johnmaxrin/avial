#!/usr/bin/env python3
"""Export a model of frontends/torch/models.py through ONNX, plus golden I/O.

  export.py --model mlp --out DIR

The model goes through torch.onnx.export (the torch.export-based exporter) to
DIR/NAME.onnx, then import_onnx.py turns that into DIR/NAME.mlir. The inputs
and golden outputs are PyTorch's, as in frontends/torch/export.py, so the two
frontends can be compared on the same files. Writes the same files as that
script (see frontends/README.md), skipped while the export is current.
"""
import argparse
import pathlib
import sys
import traceback

HERE = pathlib.Path(__file__).resolve().parent
FRONTENDS = HERE.parent
sys.path[:0] = [str(HERE), str(FRONTENDS / "torch"), str(FRONTENDS / "common")]
import artifacts  # noqa: E402
import exporting  # noqa: E402  (frontends/torch/exporting.py)

# The packages whose versions an export depends on, besides those exporting.py names for the model. onnxscript's constant
# folding works on onnx-ir's classes.
PACKAGES = ("torch", "torchvision", "torch-mlir", "onnx", "onnxscript", "onnx-ir")
# The models imported with import_onnx.py's constant folding: they build the masks of their shifted windows by assigning
# to slices of a constant, which torch-mlir imports as tm_tensor.scatter, an op DHIR does not have.
FOLD_CONSTANTS = ("swin_small_cfg", "swin_t")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a name from frontends/torch/models.py")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--opset", type=int,
                    help="ONNX opset to export and import at (default: import_onnx.py's)")
    args = ap.parse_args()

    name, out = args.model, args.out
    scripts = (HERE / "export.py", HERE / "import_onnx.py", FRONTENDS / "torch" / "exporting.py",
               FRONTENDS / "torch" / "models.py", FRONTENDS / "common" / "artifacts.py")
    key = artifacts.cache_key(scripts, name, args.seed, args.opset, packages=exporting.packages(name, PACKAGES))
    if artifacts.is_current(out, name, key):
        return

    import onnx
    import torch
    import import_onnx
    import models  # frontends/torch/models.py

    if name not in models.MODELS:
        sys.exit(f"export.py: error: unknown model {name!r}; known: {', '.join(models.MODELS)}")
    opset = args.opset or import_onnx.DEFAULT_OPSET
    onnx_path = out / f"{name}.onnx"
    try:
        model, inputs, outputs = models.run(name, args.seed)
        exporting.check_packages(name)
        out.mkdir(parents=True, exist_ok=True)
        # Export at the opset the import will use, so that --opset also takes effect below the
        # exporter's default (import_onnx.py only upgrades).
        torch.onnx.export(model, inputs, dynamo=True, opset_version=opset).save(str(onnx_path))
        mlir = import_onnx.import_onnx(onnx.load(onnx_path), name, opset,
                                       fold_constants=name in FOLD_CONSTANTS)
        artifacts.write(out, name, mlir, [x.numpy() for x in inputs],
                        [y.numpy() for y in outputs], key, frontend="onnx", opset=opset,
                        seed=args.seed, torch=torch.__version__, onnx=onnx.__version__,
                        **models.declared_checks(name, model, inputs, outputs))
    except Exception as e:  # name the kind of error: a bare KeyError or ImportError says little
        reason = e
        while reason.__cause__:  # torch.onnx.export wraps the reason in an error of its own with general advice
            reason = reason.__cause__
        print(f"export.py: error: {type(reason).__name__}: {exporting.first_error(str(reason))}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
