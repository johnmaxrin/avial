#!/usr/bin/env python3
"""Export a model of frontends/torch/models.py through TOSA, plus golden I/O.

  export.py --model mlp --out DIR

torch-mlir lowers the model to TOSA instead of linalg, and MLIR's own passes
(PIPELINE, run in torch-mlir's bindings) turn the TOSA into linalg on tensors.
DHIR sees other linalg than through the torch frontend: convolutions and
pooling are NHWC between transposes, matrix products have a batch dimension.
The inputs and golden outputs are PyTorch's, as in frontends/torch/export.py.
Writes the same files as that script (see frontends/README.md), skipped while
the export is current.

  --keep-tosa   also writes DIR/NAME.tosa.mlir, the TOSA before PIPELINE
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

PACKAGES = ("torch", "torchvision", "torch-mlir")  # and those exporting.py names for the model
# What fx.export_and_import(output_type="tosa") runs on its output_type="torch". The error it raises does not say which
# op failed; that of run_passes does.
TO_TOSA = "builtin.module(torch-backend-to-tosa-backend-pipeline)"
# The passes with which torch-mlir runs its own TOSA tests (tosa_backends/linalg_on_tensors.py in its
# torch_mlir_e2e_test). Canonicalization then removes the shape constants (tosa.const_shape) they leave behind.
PIPELINE = ("builtin.module(func.func(tosa-to-arith,tosa-to-scf,tosa-optional-decompositions,tosa-to-linalg-named,"
            "tosa-to-linalg,tosa-to-tensor,tosa-to-arith,canonicalize))")
# Dialects that must be gone after PIPELINE. The passes report success with ops of them left.
SOURCE_DIALECTS = ("tosa", "torch", "torch_c")


def leftover(operation):
    """The name of the first op inside operation that belongs to SOURCE_DIALECTS, or None."""
    for region in operation.regions:
        for block in region:
            for op in block:
                if op.operation.name.split(".")[0] in SOURCE_DIALECTS:
                    return op.operation.name
                if found := leftover(op.operation):
                    return found
    return None


def run_passes(module, pipeline):
    """Runs a pass pipeline on a module, in place. Raises an MLIRError with the diagnostics if it fails."""
    from torch_mlir.passmanager import PassManager

    module.context.emit_error_diagnostics = False  # fx turns it on: print them, and leave them out of the error
    PassManager.parse(pipeline, context=module.context).run(module.operation)


def to_linalg(module):
    """Lowers a module of TOSA to linalg on tensors, in place. ValueError if an op of TOSA is left."""
    run_passes(module, PIPELINE)
    if op := leftover(module.operation):
        raise ValueError(f"{op} is left after the lowering of TOSA to linalg")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a name from frontends/torch/models.py")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-tosa", action="store_true",
                    help="also write NAME.tosa.mlir, the module before its lowering to linalg")
    args = ap.parse_args()

    name, out = args.model, args.out
    scripts = (HERE / "export.py", FRONTENDS / "torch" / "exporting.py", FRONTENDS / "torch" / "models.py",
               FRONTENDS / "common" / "artifacts.py")
    key = artifacts.cache_key(scripts, name, args.seed, TO_TOSA, PIPELINE,
                              packages=exporting.packages(name, PACKAGES))
    if artifacts.is_current(out, name, key) and not args.keep_tosa:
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
        module = fx.export_and_import(exporting.export_program(model, inputs), output_type="torch", func_name=name,
                                      decomposition_table={})  # export_program has decomposed it
        run_passes(module, TO_TOSA)
        if args.keep_tosa:
            (out / f"{name}.tosa.mlir").write_text(module.operation.get_asm())
        to_linalg(module)
        artifacts.write(out, name, module.operation.get_asm(), [x.numpy() for x in inputs],
                        [y.numpy() for y in outputs], key, frontend="tosa", pipeline=PIPELINE,
                        seed=args.seed, torch=torch.__version__,
                        **models.declared_checks(name, model, inputs, outputs))
    except Exception as e:  # the message of a failed pass holds all diagnostics; the first names the op
        print(f"export.py: error: {type(e).__name__}: {exporting.first_error(str(e))}", file=sys.stderr)
        traceback.print_exc()  # the other diagnostics, and where a mistake in a model or a script is
        sys.exit(1)


if __name__ == "__main__":
    main()
