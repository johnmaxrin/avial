#!/usr/bin/env python3
"""Export a model of models.py (JAX, Flax or Keras) through StableHLO to tensor-level MLIR, plus golden I/O.

  export.py --model jax_mlp --out DIR

jax.export writes the model, with its weights as constants, as a portable StableHLO artifact. torch-mlir's Python
package has StableHLO's reader for it and the passes that turn it into linalg on tensors
(frontends/common/stablehlo_to_linalg.py). The golden outputs are those of jax.jit on the CPU. Writes the same files as
the other frontends (see frontends/README.md), skipped while the export is current.

  --keep-stablehlo   also writes DIR/NAME.stablehlo.mlir, the StableHLO before its lowering

Runs in the environment of requirements.txt and requirements-no-deps.txt, which has no torch.
"""
import argparse
import os
import pathlib
import re
import sys
import traceback
from importlib.metadata import version

HERE = pathlib.Path(__file__).resolve().parent
FRONTENDS = HERE.parent
sys.path.insert(0, str(FRONTENDS / "common"))
sys.path.append(str(FRONTENDS / "torch"))  # last: it has a models.py too
import artifacts  # noqa: E402
import exporting  # noqa: E402  (frontends/torch/exporting.py)
import stablehlo_to_linalg  # noqa: E402

PACKAGES = ("jax", "jaxlib", "flax", "keras", "keras-hub", "torch-mlir")


def first_error(text):
    """exporting.first_error(text) without the location that JAX gives an op, a name, often with another location in
    parentheses ("jit(f)/sort"("f"("models.py":7:3 to :9))): conformance.py cuts a reason off after 160 characters."""
    return re.sub(r'^"[^"]*"(\(.*?\)+)?: ', "", exporting.first_error(text))


def check_inputs(names, inputs, exported):
    """Raises a ValueError if the exported function does not take exactly these inputs. jax.jit leaves out an argument
    that has no effect on the results, and turns 64-bit numbers into 32-bit ones; a test's driver, which reads one file
    for each argument of the function, would then give it wrong data."""
    if unused := [name for i, name in enumerate(names) if i not in exported.module_kept_var_idx]:
        raise ValueError(f"the model does not use its input {', '.join(map(str, unused))}")
    for name, x, taken in zip(names, inputs, exported.in_avals):
        if x.dtype != taken.dtype:
            raise ValueError(f"input {name} is {x.dtype}, but the exported function takes {taken.dtype}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a name from models.py")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-stablehlo", action="store_true",
                    help="also write NAME.stablehlo.mlir, the module before its lowering to linalg")
    args = ap.parse_args()

    name, out = args.model, args.out
    scripts = (HERE / "export.py", HERE / "models.py", FRONTENDS / "common" / "artifacts.py",
               FRONTENDS / "common" / "stablehlo_to_linalg.py")
    key = artifacts.cache_key(scripts, name, args.seed, packages=PACKAGES)
    if artifacts.is_current(out, name, key) and not args.keep_stablehlo:
        return

    # Settings of the user would change an export without making it out of date: those in the environment, and Keras's
    # in ~/.keras/keras.json, which it does not find under this path.
    for variable in [v for v in os.environ if v.startswith(("JAX_", "KERAS_"))]:
        del os.environ[variable]
    os.environ["KERAS_HOME"] = os.devnull
    os.environ["KERAS_BACKEND"] = "jax"  # Keras's default is TensorFlow, which is not installed
    import jax
    import numpy as np

    jax.config.update("jax_platforms", "cpu")
    jax.config.update("jax_default_matmul_precision", "highest")
    import models

    if name not in models.MODELS:
        sys.exit(f"export.py: error: unknown model {name!r}; known: {', '.join(models.MODELS)}")
    try:
        out.mkdir(parents=True, exist_ok=True)
        stablehlo_file = out / f"{name}.stablehlo.mlir"
        stablehlo_file.unlink(missing_ok=True)  # that of an older export
        apply, params, inputs = models.MODELS[name](args.seed)
        # A dict becomes one argument for each entry; NAME.json records which is which.
        names = list(inputs) if isinstance(inputs, dict) else None
        arrays = list(inputs.values()) if names else list(inputs)

        def entry(*xs):
            return jax.tree.leaves(apply(params, dict(zip(names, xs))) if names else apply(params, *xs))

        function = jax.jit(entry)
        outputs = [np.asarray(y) for y in function(*arrays)]
        exported = jax.export.export(function)(*(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in arrays))
        check_inputs(names or range(len(arrays)), arrays, exported)
        stablehlo = stablehlo_to_linalg.import_stablehlo()
        from torch_mlir.ir import Context

        with Context() as context:
            stablehlo.register_dialect(context)
            module = stablehlo.deserialize_portable_artifact(context, exported.mlir_module_serialized)
            if args.keep_stablehlo:
                stablehlo_file.write_text(module.operation.get_asm())
            stablehlo_to_linalg.to_linalg(module, name)
            artifacts.write(out, name, module.operation.get_asm(), arrays, outputs, key, frontend="jax",
                            pipeline=stablehlo_to_linalg.PIPELINE, seed=args.seed,
                            **({"input_names": names} if names else {}),
                            **{p.replace("-", "_"): version(p) for p in PACKAGES})
    except Exception as e:  # the message of a failed pass holds all diagnostics; the first names the op
        print(f"export.py: error: {type(e).__name__}: {first_error(str(e))}", file=sys.stderr)
        traceback.print_exc()  # the other diagnostics, and where a mistake in a model or a script is
        sys.exit(1)


if __name__ == "__main__":
    main()
