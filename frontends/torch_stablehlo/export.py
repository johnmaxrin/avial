#!/usr/bin/env python3
"""Export a model of frontends/torch/models.py through StableHLO, plus golden I/O.

  export.py --model mlp --out DIR

torch-mlir lowers the model to StableHLO instead of linalg, and the passes that the jax frontend uses
(frontends/common/stablehlo_to_linalg.py) turn that into linalg on tensors. The inputs and golden outputs are PyTorch's,
as in frontends/torch/export.py. Writes the same files as that script (see frontends/README.md), skipped while the
export is current.

  --keep-stablehlo   also writes DIR/NAME.stablehlo.mlir, the StableHLO before its lowering
"""
import argparse
import pathlib
import sys
import traceback

HERE = pathlib.Path(__file__).resolve().parent
FRONTENDS = HERE.parent
sys.path[:0] = [str(FRONTENDS / "torch"), str(FRONTENDS / "common")]
import artifacts  # noqa: E402
import exporting  # noqa: E402  (frontends/torch/exporting.py)
import stablehlo_to_linalg  # noqa: E402

PACKAGES = ("torch", "torchvision", "torch-mlir")  # and those exporting.py names for the model
# What fx.export_and_import(output_type="stablehlo") runs on its output_type="torch". The error it raises does not say
# which op failed; that of stablehlo_to_linalg.run_passes does.
TO_STABLEHLO = "builtin.module(torch-backend-to-stablehlo-backend-pipeline{allow-non-finites=true})"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a name from frontends/torch/models.py")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-stablehlo", action="store_true",
                    help="also write NAME.stablehlo.mlir, the module before its lowering to linalg")
    args = ap.parse_args()

    name, out = args.model, args.out
    scripts = (HERE / "export.py", FRONTENDS / "torch" / "exporting.py", FRONTENDS / "torch" / "models.py",
               FRONTENDS / "common" / "artifacts.py", FRONTENDS / "common" / "stablehlo_to_linalg.py")
    key = artifacts.cache_key(scripts, name, args.seed, TO_STABLEHLO, packages=exporting.packages(name, PACKAGES))
    if artifacts.is_current(out, name, key) and not args.keep_stablehlo:
        return

    import torch
    from torch_mlir import fx
    import models  # frontends/torch/models.py

    if name not in models.MODELS:
        sys.exit(f"export.py: error: unknown model {name!r}; known: {', '.join(models.MODELS)}")
    try:
        model, inputs, outputs = models.run(name, args.seed)
        exporting.check_packages(name)
        out.mkdir(parents=True, exist_ok=True)
        stablehlo_file = out / f"{name}.stablehlo.mlir"
        stablehlo_file.unlink(missing_ok=True)  # that of an older export
        module = fx.export_and_import(exporting.export_program(model, inputs), output_type="torch", func_name=name,
                                      decomposition_table={})  # export_program has decomposed it
        stablehlo_to_linalg.run_passes(module, TO_STABLEHLO)
        if args.keep_stablehlo:
            stablehlo_file.write_text(module.operation.get_asm())
        stablehlo_to_linalg.to_linalg(module, name)
        artifacts.write(out, name, module.operation.get_asm(), [x.numpy() for x in inputs],
                        [y.numpy() for y in outputs], key, frontend="torch_stablehlo",
                        pipeline=stablehlo_to_linalg.PIPELINE, seed=args.seed, torch=torch.__version__,
                        **models.declared_checks(name, model, inputs, outputs))
    except Exception as e:  # the message of a failed pass holds all diagnostics; the first names the op
        print(f"export.py: error: {type(e).__name__}: {exporting.first_error(str(e))}", file=sys.stderr)
        traceback.print_exc()  # the other diagnostics, and where a mistake in a model or a script is
        sys.exit(1)


if __name__ == "__main__":
    main()
