"""The files a frontend writes for a model, shared by the frontends' exporters.

For a model NAME, in one directory: NAME.mlir, NAME.in<i>.bin, NAME.expected<j>.bin,
NAME.json, and NAME.cache_key, which lets an unchanged export be skipped.
"""
import hashlib
import json
import pathlib


def cache_key(scripts, *args, packages=()):
    """Digest of the scripts that make an export, their arguments and package versions."""
    h = hashlib.sha256()
    for script in scripts:
        h.update(pathlib.Path(script).read_bytes())
    h.update(repr(args).encode())
    try:
        from importlib.metadata import version

        for pkg in packages:
            h.update(f"{pkg}={version(pkg)}".encode())
    except Exception:  # metadata missing: the export is then never reused
        h.update(b"unknown-versions")
    return h.hexdigest()


def is_current(out, name, key):
    stamp = out / f"{name}.cache_key"
    return stamp.exists() and stamp.read_text().strip() == key


def check_golden(name, j, y):
    """Raises when output j (a numpy array) cannot tell a right result from a wrong one."""
    import numpy as np

    if not np.isfinite(y).all():
        raise ValueError(f"{name}: expected output {j} is not finite")
    if y.size > 1 and (y == y.flat[0]).all():
        raise ValueError(f"{name}: expected output {j} is constant")
    if y.ndim >= 2 and y.shape[0] > 1:
        rows = y.reshape(y.shape[0], -1)
        if (rows == rows[0]).all():
            raise ValueError(f"{name}: expected output {j} has identical batch rows")


def write(out, name, mlir, inputs, outputs, key, **meta):
    """Writes a model's files. inputs and outputs are numpy arrays."""
    for j, y in enumerate(outputs):
        check_golden(name, j, y)
    (out / f"{name}.mlir").write_text(mlir)
    for i, x in enumerate(inputs):
        x.tofile(out / f"{name}.in{i}.bin")
    for j, y in enumerate(outputs):
        y.tofile(out / f"{name}.expected{j}.bin")
    describe = lambda a: {"shape": list(a.shape), "dtype": str(a.dtype)}
    meta.update(function=name, inputs=[describe(x) for x in inputs],
                outputs=[describe(y) for y in outputs])
    (out / f"{name}.json").write_text(json.dumps(meta, indent=2) + "\n")
    (out / f"{name}.cache_key").write_text(key + "\n")
