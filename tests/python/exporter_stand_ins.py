"""Shared by the tests of the exporters that lower models of frontends/torch/models.py with torch-mlir's passes (tosa,
torch_stablehlo): stand-ins for torch, torch-mlir, its ops and the models. No torch needed."""
import contextlib
import importlib.util
import io
import pathlib
import sys
import tempfile
import types
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[2]


def exporter(frontend):
    """frontends/<frontend>/export.py as a module."""
    spec = importlib.util.spec_from_file_location(f"{frontend}_export", REPO / "frontends" / frontend / "export.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def op(name, *bodies):
    """An op as torch-mlir's bindings show it: .operation, .name, .regions of blocks of ops."""
    o = types.SimpleNamespace(name=name, regions=[[list(body)] for body in bodies])
    o.operation = o
    return o


def run_main(export, name, passes, options=(), files=None):
    """Runs the exporter's main() with --model NAME, and stand-ins for torch, torch-mlir, artifacts.py and models.py,
    which knows one model, m; passes is the patch that replaces the lowering. options are more command-line options;
    if there are any, the export counts as current. files, {name: text}, are in the output directory beforehand.
    Returns what main() gives to sys.exit (None if it succeeds), its stderr, and a namespace: written, the metadata of
    each artifacts.write; scripts, the files that the cache key depends on; files, {name: text} of the output
    directory when main() is done."""
    seen = types.SimpleNamespace(written=[], scripts=[], files={})
    module = types.SimpleNamespace(operation=types.SimpleNamespace(get_asm=lambda: "asm"))
    tensor = types.SimpleNamespace(numpy=lambda: "array")
    modules = {
        "torch": types.SimpleNamespace(__version__="1"),
        "torch_mlir": types.SimpleNamespace(fx=types.SimpleNamespace(export_and_import=lambda *a, **k: module)),
        "models": types.SimpleNamespace(MODELS={"m": None}, run=lambda name, seed: ("model", [tensor], [tensor]),
                                        declared_checks=lambda *a: {"rtol": 5e-4})}
    err, code = io.StringIO(), None
    with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, modules), \
            mock.patch.object(sys, "path", list(sys.path)), \
            mock.patch.multiple(export.artifacts, is_current=lambda *a: bool(options),
                                cache_key=lambda scripts, *a, **k: seen.scripts.extend(scripts),
                                write=lambda *a, **k: seen.written.append(k)), \
            mock.patch.object(export.exporting, "export_program", lambda model, inputs: model), passes, \
            mock.patch.object(sys, "argv", ["export.py", "--model", name, "--out", tmp, *options]), \
            contextlib.redirect_stderr(err):
        out = pathlib.Path(tmp)
        for file, text in (files or {}).items():
            (out / file).write_text(text)
        try:
            export.main()
        except SystemExit as e:
            code = e.code
        seen.files = {p.name: p.read_text() for p in out.iterdir()}
    return code, err.getvalue(), seen
