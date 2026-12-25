"""frontends/jax/export.py, on stand-ins for JAX, torch-mlir and the models, and the requirements files of the frontend.
Neither JAX nor numpy needed."""
import builtins
import contextlib
import importlib.util
import io
import os
import pathlib
import re
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[2]
JAX = REPO / "frontends" / "jax"
spec = importlib.util.spec_from_file_location("jax_export", JAX / "export.py")
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)
lowering = export.stablehlo_to_linalg


def array(dtype="float32", shape=(2, 3)):
    return types.SimpleNamespace(dtype=dtype, shape=shape)


def exported(*inputs, kept=None):
    """What check_inputs reads of a jax.export.Exported for these inputs."""
    return types.SimpleNamespace(module_kept_var_idx=tuple(range(len(inputs)) if kept is None else kept),
                                 in_avals=inputs, mlir_module_serialized=b"")


class CheckInputs(unittest.TestCase):
    ids, x = array("int64"), array()

    def test_unused(self):
        """The function would have one argument less, and read the first input's file for the second."""
        with self.assertRaisesRegex(ValueError, "^the model does not use its input token_ids$"):
            export.check_inputs(["token_ids", "x"], (self.ids, self.x), exported(self.ids, self.x, kept=[1]))

    def test_converted(self):
        with self.assertRaisesRegex(ValueError, "^input token_ids is int64, but the exported function takes int32$"):
            export.check_inputs(["x", "token_ids"], (self.x, self.ids), exported(self.x, array("int32")))

    def test_fitting(self):
        export.check_inputs(["x"], (self.x,), exported(self.x))


class FirstError(unittest.TestCase):
    def test_locations_of_jax(self):
        reason = "failed to legalize operation 'chlo.top_k'"
        for location in ('"jit(f)": ', '"top_k"("/a (b)/models.py":7:3): ',
                         '"top_k:"("jit(f)/top_k"("f"("/a/models.py":7:3 to :9))): ', ""):
            with self.subTest(location=location):
                message = f"Failure while executing pass pipeline:\nerror: {location}{reason}"
                self.assertEqual(export.first_error(message), reason)


class Main(unittest.TestCase):
    """main(), with stand-ins for jax, torch-mlir, the models and the files it writes."""

    def export(self, *options, inputs=(array(),), left=(), current=False, env=None, model="m"):
        """What export.py gives to sys.exit (None if it succeeds) and prints on stderr. self.written has the arguments
        of each artifacts.write, self.key those of artifacts.cache_key, self.files the output directory's files;
        self.seen has the environment when jax was imported, the settings given to jax.config, the seed of the builder,
        and what the model was called with."""
        self.written, self.key, self.files, self.seen = [], None, {}, {"config": {}}
        real_import = builtins.__import__

        def importing(name, *args, **kwargs):
            if name == "jax":
                self.seen.setdefault("env", dict(os.environ))
            return real_import(name, *args, **kwargs)

        def build(seed):
            self.seen.update(seed=seed)
            return lambda params, *xs: self.seen.update(xs=xs) or {"b": params, "a": "result a"}, "the weights", inputs

        @contextlib.contextmanager
        def context():
            yield types.SimpleNamespace()

        jax = types.ModuleType("jax")
        jax.config = types.SimpleNamespace(update=self.seen["config"].__setitem__)
        jax.jit = lambda f: lambda *xs: [f"jitted {y}" for y in f(*xs)]
        jax.tree = types.SimpleNamespace(leaves=lambda tree: [tree[k] for k in sorted(tree)])
        jax.ShapeDtypeStruct = lambda shape, dtype: types.SimpleNamespace(shape=shape, dtype=dtype)
        jax.export = types.SimpleNamespace(export=lambda f: exported)
        module = types.SimpleNamespace(operation=types.SimpleNamespace(get_asm=lambda: "asm"))
        binding = types.SimpleNamespace(register_dialect=lambda c: None,
                                        deserialize_portable_artifact=lambda c, artifact: module)
        modules = {"jax": jax, "numpy": types.SimpleNamespace(asarray=lambda y: y),
                   "models": types.SimpleNamespace(MODELS={"m": build}),
                   "torch_mlir": types.ModuleType("torch_mlir"),
                   "torch_mlir.ir": types.SimpleNamespace(Context=context)}
        if current:  # nothing may be imported then
            modules = {"jax": None, "models": None, "torch_mlir": None}
        err, code = io.StringIO(), None
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, modules), \
                mock.patch.dict(os.environ, env or {}), mock.patch.object(builtins, "__import__", importing), \
                mock.patch.object(export, "version", lambda package: "1"), \
                mock.patch.multiple(export.artifacts, is_current=lambda *a: current or "--keep-stablehlo" in options,
                                    cache_key=lambda *a, **k: setattr(self, "key", (a, k)),
                                    write=lambda *a, **k: self.written.append((a, k))), \
                mock.patch.multiple(lowering, run_passes=mock.Mock(), leftovers=lambda op: list(left),
                                    import_stablehlo=lambda: binding, clean=lambda module, name: None), \
                mock.patch.object(sys, "argv", ["export.py", "--model", model, "--out", tmp, *options]), \
                contextlib.redirect_stderr(err):
            (pathlib.Path(tmp) / "m.stablehlo.mlir").write_text("old")
            try:
                export.main()
            except SystemExit as e:
                code = e.code
            self.files = {p.name: p.read_text() for p in pathlib.Path(tmp).iterdir()}
        return code, err.getvalue()

    def test_what_is_written(self):
        x = array()
        self.assertEqual(self.export("--seed", "3", inputs=(x,)), (None, ""))
        [((_, name, mlir, inputs, outputs, _), meta)] = self.written
        self.assertEqual((name, mlir, len(inputs), meta["frontend"], meta["seed"]), ("m", "asm", 1, "jax", 3))
        self.assertIs(inputs[0], x)
        self.assertEqual(outputs, ["jitted result a", "jitted the weights"])  # a dict's results by name
        self.assertNotIn("input_names", meta)
        self.assertEqual(self.seen["seed"], 3)
        self.assertEqual(self.files, {})  # the StableHLO of an older export is gone

    def test_what_makes_an_export_stale(self):
        self.export("--seed", "3")
        (scripts, *others), packages = self.key
        self.assertLessEqual({JAX / "export.py", JAX / "models.py",
                              REPO / "frontends" / "common" / "stablehlo_to_linalg.py"}, set(scripts))
        self.assertEqual((others, packages), (["m", 3], {"packages": export.PACKAGES}))
        self.assertLessEqual({"jax", "jaxlib", "flax", "keras", "keras-hub", "torch-mlir"}, set(export.PACKAGES))

    def test_dict_of_inputs(self):
        """One argument for each entry, in the dict's order, which is not that of the names."""
        inputs = {"token_ids": array("int32"), "padding_mask": array("int32")}
        self.assertEqual(self.export(inputs=inputs), (None, ""))
        [((_, _, _, written, _, _), meta)] = self.written
        self.assertEqual(meta["input_names"], ["token_ids", "padding_mask"])
        self.assertIs(written[0], inputs["token_ids"])
        self.assertIs(written[1], inputs["padding_mask"])
        [called_with] = self.seen["xs"]
        self.assertEqual({k: id(v) for k, v in called_with.items()}, {k: id(v) for k, v in inputs.items()})

    def test_settings_of_the_user_do_not_count(self):
        self.export(env={"KERAS_BACKEND": "torch", "KERAS_HOME": "/home/me/.keras", "KERAS_X64_MODE": "1",
                         "JAX_ENABLE_X64": "1"})
        self.assertEqual({k: v for k, v in self.seen["env"].items() if k.startswith(("JAX_", "KERAS_"))},
                         {"KERAS_BACKEND": "jax", "KERAS_HOME": os.devnull})
        self.assertEqual(self.seen["config"], {"jax_platforms": "cpu", "jax_default_matmul_precision": "highest"})

    def test_a_current_export_imports_nothing(self):
        self.assertEqual(self.export(current=True), (None, ""))
        self.assertEqual(self.written, [])

    def test_unknown_model(self):
        self.assertEqual(self.export(model="x"), ("export.py: error: unknown model 'x'; known: m", ""))
        self.assertEqual(self.written, [])

    def test_failure(self):
        """The first line names the op, which is what the tools report; the traceback follows."""
        code, err = self.export(left=["stablehlo.sort"])
        self.assertEqual((code, self.written, self.files), (1, [], {}))
        self.assertTrue(err.startswith("export.py: error: ValueError: no lowering to linalg for stablehlo.sort\n"), err)
        self.assertIn("to_linalg", err.split("\n", 1)[1])

    def test_inputs_are_checked(self):
        with mock.patch.object(export, "check_inputs", side_effect=ValueError("no")) as check:
            self.assertEqual(self.export()[0], 1)
        self.assertEqual((list(check.call_args.args[0]), self.written), ([0], []))

    def test_keep_stablehlo(self):
        """It is written although the export is current, and also when an op has no lowering: then it is needed most."""
        self.assertEqual(self.export("--keep-stablehlo", left=["stablehlo.sort"])[0], 1)
        self.assertEqual(self.files, {"m.stablehlo.mlir": "asm"})


def pins(path):
    """{package: version} of a requirements file, whose lines must all be comments or exact pins."""
    lines = [line for line in path.read_text().splitlines() if line and not line.startswith(("#", "--"))]
    return dict(re.fullmatch(r"([\w-]+)==(\S+)", line).groups() for line in lines)


class Requirements(unittest.TestCase):
    def test_no_tensorflow(self):
        """keras-hub requires tensorflow-text, so it must stay in the file that is installed without dependencies."""
        installed = pins(JAX / "requirements.txt")
        self.assertFalse([p for p in installed if p.startswith("tensorflow") or p == "keras-hub"])
        self.assertEqual(list(pins(JAX / "requirements-no-deps.txt")), ["keras-hub"])

    def test_same_versions_as_the_other_tests(self):
        """CI runs lit and the whole job in the environment of a frontend that has its own."""
        ours, theirs = pins(JAX / "requirements.txt"), pins(REPO / "tests" / "linalg" / "requirements.txt")
        self.assertEqual({p: ours.get(p) for p in ("lit", "psutil", "torch-mlir")},
                         {p: theirs[p] for p in ("lit", "psutil", "torch-mlir")})


if __name__ == "__main__":
    unittest.main()
