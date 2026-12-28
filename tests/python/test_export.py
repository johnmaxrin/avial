"""The command lines of the exporters of the models of frontends/torch/models.py (those of the torch, onnx, tosa and
torch_stablehlo frontends), what makes their exports out of date, and how they fail. None of it needs torch: an exporter
reads its command line and compares versions before it imports torch, and stand-ins replace torch and the models after
that."""
import ast
import contextlib
import importlib.metadata
import importlib.util
import io
import pathlib
import subprocess
import sys
import tempfile
import types
import unittest
import unittest.mock

REPO = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = REPO / "frontends" / "torch" / "export.py"
MODELS_PY = REPO / "frontends" / "torch" / "models.py"
sys.path[:0] = [str(REPO / "frontends" / "torch"), str(REPO / "frontends" / "common")]
import artifacts  # noqa: E402
import exporting  # noqa: E402
import manifest  # noqa: E402


def exporter(frontend):
    spec = importlib.util.spec_from_file_location(f"{frontend}_export", REPO / "frontends" / frontend / "export.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EXPORTERS = {frontend: exporter(frontend) for frontend in ("torch", "onnx", "tosa", "torch_stablehlo")}


class OutputType(unittest.TestCase):
    def test_only_linalg_is_offered(self):
        """DHIR compiles linalg; a TOSA or StableHLO export would only fail later, in dhir-opt."""
        with tempfile.TemporaryDirectory() as tmp:
            for output_type in ("tosa", "stablehlo"):
                with self.subTest(output_type=output_type):
                    r = subprocess.run([sys.executable, str(SCRIPT), "--model", "mlp", "--out", tmp, "--output-type",
                                        output_type], capture_output=True, text=True, timeout=60)
                    self.assertEqual(r.returncode, 2, r.stderr)
                    self.assertIn(f"invalid choice: '{output_type}'", r.stderr)
                    self.assertIn("linalg-on-tensors", r.stderr)


class CacheKey(unittest.TestCase):
    """The version of a package that only some models are built with is part of the cache key of these models alone."""

    def key(self, export, model, **versions):
        keys = []
        with unittest.mock.patch.object(importlib.metadata, "version", lambda package: versions.get(package, "1")), \
                unittest.mock.patch.object(artifacts, "is_current", lambda out, name, key: keys.append(key) or True), \
                unittest.mock.patch.object(sys, "argv", ["export.py", "--model", model, "--out", "unused"]):
            export.main()
        return keys[0]

    def test_packages_of_some_models(self):
        for frontend, export in EXPORTERS.items():
            for model, package, counts in (("bert_tiny", "transformers", True), ("mixer_s16", "timm", True),
                                           ("bert_tiny", "timm", False), ("mlp", "transformers", False),
                                           ("mlp", "torch", True)):
                with self.subTest(frontend=frontend, model=model, package=package):
                    self.assertEqual(self.key(export, model) != self.key(export, model, **{package: "2"}), counts)

    def test_scripts(self):
        """Every script that has a part in an export counts."""
        for frontend, export in EXPORTERS.items():
            with self.subTest(frontend=frontend), \
                    unittest.mock.patch.object(artifacts, "cache_key", side_effect=lambda *a, **k: "key") as cache_key:
                self.key(export, "mlp")
                scripts = {str(path.relative_to(REPO / "frontends")) for path in cache_key.call_args.args[0]}
                self.assertLessEqual({f"{frontend}/export.py", "torch/exporting.py", "torch/models.py",
                                      "common/artifacts.py"}, scripts)
                self.assertEqual("onnx/import_onnx.py" in scripts, frontend == "onnx")


class Failures(unittest.TestCase):
    """An export that fails prints an `error:` line, from which conformance.py takes the reason, and the traceback."""

    def fails(self, export, run, **modules):
        stand_ins = {"torch": types.SimpleNamespace(), "torch_mlir": types.SimpleNamespace(fx=None),
                     "onnx": types.SimpleNamespace(), "import_onnx": types.SimpleNamespace(DEFAULT_OPSET=20),
                     "models": types.SimpleNamespace(MODELS={"m": None}, run=run), **modules}
        stderr = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, unittest.mock.patch.dict(sys.modules, stand_ins), \
                unittest.mock.patch.object(sys, "argv", ["export.py", "--model", "m", "--out", tmp]), \
                contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as cm:
            export.main()
        self.assertEqual(cm.exception.code, 1)
        self.assertIn("Traceback", stderr.getvalue())
        return stderr.getvalue().splitlines()[0]

    def test_a_builder_that_raises(self):
        def run(name, seed):
            raise TypeError("BertConfig has no hiden_size")

        for frontend, export in EXPORTERS.items():
            with self.subTest(frontend=frontend):
                self.assertEqual(self.fails(export, run),
                                 "export.py: error: TypeError: BertConfig has no hiden_size")

    def test_a_failed_pass_names_the_op(self):
        """The message of torch-mlir starts with a headline that is the same whichever op stopped it."""
        def run(name, seed):
            raise RuntimeError("Lowering Torch Backend IR failed with the following diagnostics:\n\n"
                               "python exception: Failure while executing pass pipeline\n"
                               "error: unknown: failed to legalize operation 'torch.aten.f'\nnote: unknown: see")

        for frontend, export in EXPORTERS.items():
            with self.subTest(frontend=frontend):
                self.assertEqual(self.fails(export, run),
                                 "export.py: error: RuntimeError: failed to legalize operation 'torch.aten.f'")

    def test_the_reason_is_the_root_cause_in_onnx(self):
        """torch.onnx.export wraps the error that says what went wrong, twice, in ones with general advice."""
        def run(name, seed):
            node = RuntimeError("Error when translating node f")
            node.__cause__ = ValueError("No ONNX function for m.f")
            raise RuntimeError("Failed to convert the exported program") from node

        self.assertEqual(self.fails(EXPORTERS["onnx"], run), "export.py: error: ValueError: No ONNX function for m.f")

    def test_a_model_missing_from_the_packages(self):
        for frontend, export in EXPORTERS.items():
            with self.subTest(frontend=frontend):
                line = self.fails(export, lambda name, seed: (None, (), ()), transformers=types.SimpleNamespace())
                self.assertIn("m is built with transformers: add it to MODEL_PACKAGES", line)


class ModelPackages(unittest.TestCase):
    def test_names_are_the_models_built_with_the_package(self):
        """Follows the calls of every builder of models.py, without running it, to transformers() and timm_model()."""
        tree = ast.parse(MODELS_PY.read_text())
        calls = {node.name: {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
                 for node in tree.body if isinstance(node, ast.FunctionDef)}
        entries = next(node.value for node in tree.body
                       if isinstance(node, ast.Assign) and node.targets[0].id == "MODELS")
        roots = {"transformers": "transformers", "timm": "timm_model"}
        built_with = {package: set() for package in roots}
        for key, value in zip(entries.keys, entries.values):
            reached, todo = set(), {n.id for n in ast.walk(value) if isinstance(n, ast.Name)}
            while todo:
                name = todo.pop()
                reached.add(name)
                todo |= calls.get(name, set()) - reached
            for package, function in roots.items():
                if function in reached:
                    built_with[package].add(key.value)
        self.assertEqual({package: set(models) for package, models in exporting.MODEL_PACKAGES.items()}, built_with)
        self.assertLessEqual(set().union(*built_with.values()), manifest.builders(MODELS_PY))

    def test_every_package_has_a_key(self):
        imported = set()
        for node in ast.walk(ast.parse(MODELS_PY.read_text())):
            if isinstance(node, ast.Import):
                imported |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module.split(".")[0])
        self.assertEqual(imported - sys.stdlib_module_names - {"torch", "torchvision"}, set(exporting.MODEL_PACKAGES))


if __name__ == "__main__":
    unittest.main()
