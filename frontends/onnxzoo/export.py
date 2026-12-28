#!/usr/bin/env python3
"""Export an ONNX file of the ONNX Model Zoo, plus golden I/O.

  export.py --model mnist_12 --out DIR

models.toml names the file: a URL at huggingface.co with the commit it is
pinned to, and its SHA-256. The file is kept in $DHIR_DOWNLOADS (default
~/.cache/dhir-downloads) as onnxzoo/<first 16 digits of the checksum>.onnx; it
is fetched if it is not there, and refused if its checksum is another one. The
inputs are random, in the range models.toml gives, and the golden outputs are
what ONNX Runtime computes for them from the file as it is. The MLIR comes from
frontends/onnx/import_onnx.py, with the input shapes of models.toml where the
file's are symbolic. Writes the same files as the other exporters (see
frontends/README.md), skipped while the export is current.
"""
import argparse
import hashlib
import os
import pathlib
import re
import sys
import tempfile
import traceback
from importlib.metadata import version

HERE = pathlib.Path(__file__).resolve().parent
FRONTENDS = HERE.parent
sys.path[:0] = [str(FRONTENDS / "common"), str(FRONTENDS / "onnx"), str(FRONTENDS / "torch")]
import artifacts  # noqa: E402
import emit_driver  # noqa: E402
import exporting  # noqa: E402  (frontends/torch/exporting.py)
import frontends  # noqa: E402
import import_onnx  # noqa: E402
import manifest  # noqa: E402

FRONTEND = "onnxzoo"
PACKAGES = ("torch-mlir", "onnx", "onnxscript", "onnxruntime", "numpy")
HUB_URL = re.compile(r"https://huggingface\.co/(?P<repo>[^/]+/[^/]+)/resolve/(?P<revision>[^/]+)/(?P<path>.+)")


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def hub_file(model):
    """(repository, path in it) of a manifest entry's file. ValueError unless its url names its revision."""
    m = HUB_URL.fullmatch(model.url)
    if not m or m["revision"] != model.revision:
        raise ValueError(f"the url of {model.name} is not https://huggingface.co/OWNER/REPOSITORY/resolve/"
                         f"{model.revision}/PATH")
    return m["repo"], m["path"]


def hub_download(model, directory):
    """Downloads the file of a manifest entry into a directory and returns its path."""
    from huggingface_hub import hf_hub_download

    repo, path = hub_file(model)
    return pathlib.Path(hf_hub_download(repo, path, revision=model.revision, local_dir=directory))


def fetch(model, downloads, download=hub_download):
    """The path of a manifest entry's file, with the right checksum. It is downloaded unless it is there. The path has
    nothing but the checksum, as the key of CI's cache: an entry pinned to another file later does not meet the old one,
    and one that gets another name or url finds its file."""
    path = pathlib.Path(downloads) / FRONTEND / f"{model.sha256[:16]}.onnx"
    if path.exists():
        if (found := sha256(path)) != model.sha256:
            raise ValueError(f"{path} has the SHA-256 {found}, not {model.sha256} as in models.toml; delete it to "
                             f"fetch it again")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    # Beside its final place, where it is moved only once it is whole: another test may be fetching the same file.
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".fetch-") as tmp:
        file = download(model, tmp)
        if (found := sha256(file)) != model.sha256:
            raise ValueError(f"the file at {model.url} has the SHA-256 {found}, not {model.sha256} as in models.toml: "
                             f"check the entry's url and sha256")
        os.replace(file, path)
    return path


def input_shapes(graph_inputs, specs):
    """{input name: shape}: the file's, with the manifest's sizes for symbolic dimensions."""
    if unknown := specs.keys() - {v.name for v in graph_inputs}:
        raise ValueError(f"the model has no input {', '.join(sorted(unknown))}; its inputs: "
                         f"{', '.join(v.name for v in graph_inputs)}")
    shapes = {}
    for v in graph_inputs:
        if not v.type.HasField("tensor_type"):
            raise ValueError(f"input {v.name} is not a tensor")
        spec = specs.get(v.name, {})
        shape = spec["shape"] if "shape" in spec else import_onnx.static_shape(v)
        if shape is None or None in shape:
            raise ValueError(f"input {v.name} has {import_onnx.shape_text(shape)} in the file: models.toml must "
                             f"give one")
        shapes[v.name] = shape
    return shapes


def random_input(rng, name, shape, dtype, spec):
    """A random array: floats in [low, high), by default [0, 1), and integers from low to high, which must be given."""
    if spec.get("dtype", str(dtype)) != str(dtype):
        raise ValueError(f"input {name} is of type {dtype}, not {spec['dtype']} as in models.toml")
    if dtype.kind == "f":
        return rng.uniform(spec.get("low", 0), spec.get("high", 1), shape).astype(dtype)
    if dtype.kind not in "iu":
        raise ValueError(f"input {name} is of type {dtype}: only floats and integers are supported")
    if "low" not in spec or "high" not in spec:
        raise ValueError(f"input {name} is of type {dtype}: models.toml must give low and high")
    return rng.integers(spec["low"], spec["high"], shape, dtype=dtype, endpoint=True)


def random_inputs(proto, specs, seed):
    """{input name: random array} for an onnx.ModelProto. specs is the `inputs` of its manifest entry, or None."""
    import numpy as np
    from onnx.helper import tensor_dtype_to_np_dtype

    specs = {x["name"]: x for x in specs or []}
    inputs = import_onnx.graph_inputs(proto)
    shapes = input_shapes(inputs, specs)
    rng = np.random.default_rng(seed)
    return {v.name: random_input(rng, v.name, shapes[v.name], tensor_dtype_to_np_dtype(v.type.tensor_type.elem_type),
                                 specs.get(v.name, {})) for v in inputs}


def run_onnxruntime(path, feeds):
    """The outputs ONNX Runtime computes on the CPU, and the name of its graph optimization level (the default)."""
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.log_severity_level = 3  # errors: old files get warnings about initializers that are also inputs
    session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    return session.run(None, feeds), options.graph_optimization_level.name


def check_shapes(mlir, outputs):
    """ValueError unless the entry function of the module returns arrays of the shapes ONNX Runtime computed. They
    differ if the file declares a shape that does not go with the input shapes of models.toml."""
    for i, y in enumerate(outputs):
        if not hasattr(y, "dtype"):
            raise ValueError(f"output {i} is a {type(y).__name__}: only tensors are supported")
    results = emit_driver.parse_signature(mlir, emit_driver.find_function(mlir).end() - 1)[1]
    found, expected = [r.shape for r in results], [list(y.shape) for y in outputs]
    if found != expected:
        raise ValueError(f"the imported module returns the shapes {found}, ONNX Runtime {expected}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="the name of an entry in frontends/onnxzoo/models.toml")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--opset", type=int, default=import_onnx.DEFAULT_OPSET,
                    help="ONNX opset to upgrade the model to before the import (default: import_onnx.py's)")
    args = ap.parse_args()

    name, out = args.model, args.out
    try:
        models = {m.name: m for m in manifest.load()[FRONTEND]}
    except (frontends.RegistryError, manifest.ManifestError) as e:
        sys.exit("\n".join(f"export.py: error: {line}" for line in str(e).splitlines()))
    if name not in models:
        sys.exit(f"export.py: error: unknown model {name!r}; known: {', '.join(models)}")
    model = models[name]
    scripts = (HERE / "export.py", FRONTENDS / "onnx" / "import_onnx.py", FRONTENDS / "common" / "artifacts.py")
    # Without the url: another place for a file with the same checksum changes nothing in the export.
    key = artifacts.cache_key(scripts, name, model.sha256, model.inputs, args.seed, args.opset, packages=PACKAGES)
    if artifacts.is_current(out, name, key):
        return

    downloads = os.environ.get("DHIR_DOWNLOADS") or pathlib.Path.home() / ".cache" / "dhir-downloads"
    try:
        path = fetch(model, downloads)
        import onnx

        proto = onnx.load(path)
        feeds = random_inputs(proto, model.inputs, args.seed)
        outputs, optimization = run_onnxruntime(path, feeds)
        mlir = import_onnx.import_onnx(proto, name, args.opset, {k: list(x.shape) for k, x in feeds.items()})
        check_shapes(mlir, outputs)
        out.mkdir(parents=True, exist_ok=True)
        artifacts.write(out, name, mlir, list(feeds.values()), outputs, key, frontend=FRONTEND, seed=args.seed,
                        file=model.url, sha256=model.sha256,
                        producer=f"{proto.producer_name} {proto.producer_version}".strip(), opset=args.opset,
                        onnx=onnx.__version__, onnxruntime=version("onnxruntime"),
                        graph_optimization_level=optimization)
    except Exception as e:  # name the kind of error: a bare KeyError or ImportError says little
        print(f"export.py: error: {type(e).__name__}: {exporting.first_error(str(e))}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
