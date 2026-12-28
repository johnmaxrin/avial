"""The files a frontend writes for a model, shared by the frontends' exporters.

For a model NAME, in one directory: NAME.mlir, NAME.in<i>.bin, NAME.expected<j>.bin,
NAME.json, and NAME.cache_key, which lets an unchanged export be skipped (and NAME.lock,
which serialises writers).
"""
import fcntl
import hashlib
import json
import os
import pathlib

import emit_driver  # same directory; standard library only


def cache_key(scripts, *args, packages=()):
    """Digest of the scripts that make an export, their arguments and package versions. The scripts include models.py,
    and with it the tolerances and margins its models declare."""
    h = hashlib.sha256()
    for script in scripts:
        h.update(pathlib.Path(script).read_bytes())
    h.update(repr(args).encode())
    # check_golden measures the golden outputs against the driver's tolerances
    h.update(f"rtol={emit_driver.RTOL} atol={emit_driver.ATOL}\n".encode())
    from importlib.metadata import PackageNotFoundError, version

    for pkg in packages:
        try:
            v = version(pkg)
        except PackageNotFoundError:
            v = "not installed"
        h.update(f"{pkg}={v}\n".encode())
    return h.hexdigest()


def is_current(out, name, key):
    """True when out holds a complete export made with this key."""
    stamp = out / f"{name}.cache_key"
    if not stamp.exists() or stamp.read_text().strip() != key:
        return False
    try:
        meta = json.loads((out / f"{name}.json").read_text())
    except (OSError, ValueError):
        return False
    files = [f"{name}.mlir"] + [f"{name}.in{i}.bin" for i in range(len(meta["inputs"]))] + \
        [f"{name}.expected{j}.bin" for j in range(len(meta["outputs"]))]
    return all((out / f).exists() for f in files)


def check_golden(name, j, y, rtol=emit_driver.RTOL, atol=emit_driver.ATOL):
    """Raises when output j (a numpy array) cannot tell a right result from a wrong one.

    Float outputs are compared with a tolerance (emit_driver.py's defaults), so an
    output whose values all lie within a few tolerances of each other would also
    accept a constant result, such as all zeros, and one whose batch rows are that
    close would accept row 0 copied to every row. Float outputs must therefore
    spread over more than 100 tolerances, and each batch row must differ from row 0
    by more than 10 somewhere. Integer and bool outputs, compared exactly, must
    not be constant, and each batch row must differ from row 0 somewhere (two other
    rows may be equal)."""
    import numpy as np

    if y.dtype.kind == "f":
        if not np.isfinite(y).all():
            raise ValueError(f"{name}: expected output {j} is not finite")
        y = y.astype(np.float64)
        tol = atol + rtol * (float(np.abs(y).max()) if y.size else 0.0)
        min_spread, min_row_diff = 100 * tol, 10 * tol
    else:
        y = y.astype(np.int64)
        min_spread = min_row_diff = 0
    if y.size > 1 and not np.ptp(y) > min_spread:
        raise ValueError(f"{name}: expected output {j} is constant" if not min_spread else
                         f"{name}: expected output {j} is nearly constant: it spans "
                         f"{np.ptp(y):g}, needs more than {min_spread:g}")
    if y.ndim >= 2 and y.shape[0] > 1:
        rows = y.reshape(y.shape[0], -1)
        for r in range(1, len(rows)):
            diff = np.abs(rows[r] - rows[0]).max()
            if not diff > min_row_diff:
                raise ValueError(
                    f"{name}: expected output {j}: batch row {r} equals row 0" if not min_row_diff
                    else f"{name}: expected output {j}: batch row {r} is within {diff:g} of "
                    f"row 0, needs more than {min_row_diff:g}")


def check_margin(name, j, y, scores, margin, dim=-1, largest=True):
    """Raises when output j (argmax, argmin or topk indices, a numpy array) does not hold the winners of scores, or when
    they are not clearly ahead.

    Indices are compared exactly, but rounding may swap two candidates whose scores are nearly equal. scores is the
    float array the indices were taken from, along dim, as the largest (or smallest) entries, the first one first. In
    every row, each winner and the next candidate must be more than margin apart."""
    import numpy as np

    scores = np.moveaxis(scores.astype(np.float64), dim, -1)
    # A row of indices for each row of scores: argmax without keepdim leaves the dimension out.
    winners = np.moveaxis(y, dim, -1) if y.ndim == scores.ndim else y[..., None]
    if y.dtype.kind not in "iu" or winners.shape[:-1] != scores.shape[:-1] or \
            not ((0 <= winners) & (winners < scores.shape[-1])).all():
        raise ValueError(f"{name}: expected output {j} does not hold indices into the declared scores along dim {dim}")
    k = winners.shape[-1]
    ranked = np.sort(scores, axis=-1)
    top = (ranked[..., ::-1] if largest else ranked)[..., :k + 1]
    if not np.array_equal(np.take_along_axis(scores, winners, -1), top[..., :k]):
        raise ValueError(f"{name}: expected output {j} does not hold the indices of the "
                         f"{'largest' if largest else 'smallest'} of the declared scores along dim {dim}")
    gaps = np.abs(np.diff(top, axis=-1))
    for row in np.ndindex(gaps.shape[:-1]):
        if gaps[row].size and not gaps[row].min() > margin:
            raise ValueError(f"{name}: expected output {j}: row {', '.join(map(str, row))}: the top candidates are "
                             f"within {gaps[row].min():g} of each other, needs a margin of more than {margin:g}")


def _replace(path, write_to):
    """Writes a file with write_to(temporary path) and moves it into place, so that path holds the old or the new
    contents, never part of them."""
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    try:
        write_to(tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write(out, name, mlir, inputs, outputs, key, rtol=emit_driver.RTOL, atol=emit_driver.ATOL, margins=None, **meta):
    """Writes a model's files. inputs and outputs are numpy arrays. rtol and atol are the model's tolerances: the
    goldens are checked against them, and emit_driver.py reads them from NAME.json. margins maps the index of an
    output to the keyword arguments of its check_margin.

    The stamp NAME.cache_key is removed first and written last, so that an export that dies part-way (killed, timed
    out, disk full) is not taken for the previous one; each file is replaced whole. Writers of the same directory
    (bench.py and lit share the model cache) take turns on NAME.lock."""
    for j, y in enumerate(outputs):
        check_golden(name, j, y, rtol, atol)
    for j, kwargs in (margins or {}).items():
        check_margin(name, j, outputs[j], **kwargs)

    def describe(a):
        return {"shape": list(a.shape), "dtype": str(a.dtype)}

    meta.update(function=name, inputs=[describe(x) for x in inputs],
                outputs=[describe(y) for y in outputs], rtol=rtol, atol=atol)
    with open(out / f"{name}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stamp = out / f"{name}.cache_key"
        stamp.unlink(missing_ok=True)
        _replace(out / f"{name}.mlir", lambda p: p.write_text(mlir))
        for i, x in enumerate(inputs):
            _replace(out / f"{name}.in{i}.bin", x.tofile)
        for j, y in enumerate(outputs):
            _replace(out / f"{name}.expected{j}.bin", y.tofile)
        _replace(out / f"{name}.json", lambda p: p.write_text(json.dumps(meta, indent=2) + "\n"))
        _replace(stamp, lambda p: p.write_text(key + "\n"))
