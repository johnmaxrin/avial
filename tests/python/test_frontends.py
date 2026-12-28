"""frontends/common/frontends.py, the registry of frontends, and how conformance.py and bench.py use it: which
frontends they accept and the interpreter each exporter runs on. No framework is needed."""
import argparse
import contextlib
import functools
import io
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "frontends" / "common"))
import bench  # noqa: E402
import conformance  # noqa: E402
import frontends  # noqa: E402
import manifest  # noqa: E402

GOOD = {"name": '"fe"', "description": '"a frontend"', "requirements": '"requirements.txt"', "probe": '["json"]',
        "golden": '"torch"'}


class TempRegistry(unittest.TestCase):
    """A repository with a frontends/ directory that add() fills."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name) / "frontends"
        self.root.mkdir()
        (self.root.parent / "requirements.txt").write_text("")

    def program(self, name):
        """The path of a file that can be run, to stand for an interpreter."""
        path = self.root.parent / name
        path.write_text("#!/bin/sh\n")
        path.chmod(0o755)
        return str(path)

    def add(self, directory="fe", **fields):
        d = self.root / directory
        d.mkdir(exist_ok=True)
        (d / "export.py").write_text("")
        fields = {**GOOD, "name": f'"{directory}"', **fields}
        (d / "frontend.toml").write_text("".join(f"{k} = {v}\n" for k, v in fields.items() if v is not None))


class Registry(TempRegistry):
    def test_repository(self):
        known = frontends.discover()
        self.assertLessEqual({"torch", "onnx"}, known.keys())
        self.assertEqual((known["torch"].models_from, known["onnx"].models_from), ("", "torch"))
        for fe in known.values():
            with self.subTest(frontend=fe.name):
                self.assertTrue(fe.script.is_file())
                self.assertTrue(fe.probe)

    def test_defaults(self):
        self.add()
        fe = frontends.get("fe", self.root)
        self.assertEqual((fe.exporter, fe.models_from, fe.python, fe.python_variable, fe.probe, fe.uses),
                         ("export.py", "", "default", None, ("json",), ()))

    def test_unknown_frontend_names_the_known_ones(self):
        self.add("b_fe")
        self.add("a_fe")
        with self.assertRaisesRegex(frontends.RegistryError, "unknown frontend 'tourch'; known: a_fe, b_fe"):
            frontends.get("tourch", self.root)

    def test_bad_files(self):
        for fields, message in (({"golden": '"numpy"'}, "golden is 'numpy'; expected one of torch, onnxruntime, jax"),
                                ({"golden": None}, "missing or empty field.s. golden"),
                                ({"name": '"other"'}, "name is 'other'"),
                                ({"colour": '"red"'}, "unknown field.s. colour"),
                                ({"probe": '"json"'}, "probe must be a list of module names"),
                                ({"probe": '["json; import os"]'}, "probe must be a list of module names"),
                                ({"python": '"JAX 1"'}, "python is 'JAX 1'"),
                                ({"python": "3"}, "python must be a string"),
                                ({"exporter": '"missing.py"'}, "no exporter .*missing.py"),
                                ({"requirements": '"none.txt"'}, "no requirements file none.txt"),
                                ({"models_from": '"nowhere"'}, "models_from is 'nowhere'"),
                                ({"uses": '"requirements.txt"'}, "uses must be a list of files"),
                                ({"uses": '["requirements.txt", "none.py"]'}, "uses 'none.py', which is not a file"),
                                ({"description": '"unterminated'}, "frontend.toml: ")):
            with self.subTest(message=message):
                self.add(**fields)
                with self.assertRaisesRegex(frontends.RegistryError, message):
                    frontends.discover(self.root)

    def test_builders_come_from_a_frontend_that_has_its_own(self):
        self.add("own")
        self.add("twin", models_from='"own"')
        self.assertEqual(frontends.get("twin", self.root).models_from, "own")
        self.add("twin_of_twin", models_from='"twin"')
        with self.assertRaisesRegex(frontends.RegistryError, "models_from is 'twin'"):
            frontends.discover(self.root)

    def test_python_for(self):
        self.add()
        self.add("other", python='"venv2"')
        self.assertEqual(frontends.python_for(frontends.get("fe", self.root), {}), sys.executable)
        other = frontends.get("other", self.root)
        python = self.program("python2")
        self.assertEqual(frontends.python_for(other, {"DHIR_PYTHON_VENV2": python}), python)
        for env in ({}, {"DHIR_PYTHON_VENV2": " "}):
            with self.assertRaisesRegex(frontends.RegistryError, "set DHIR_PYTHON_VENV2 to its interpreter"):
                frontends.python_for(other, env)
        with self.assertRaisesRegex(frontends.RegistryError, "DHIR_PYTHON_VENV2 is '/none/python', which is not a prog"):
            frontends.python_for(other, {"DHIR_PYTHON_VENV2": "/none/python"})


class Tools(TempRegistry):
    """conformance.py and bench.py, up to the exporter they start."""

    def main(self, tool, *args, np=("--np", "1"), export=(1, "error: stop here")):
        """(exit status, stderr, commands run) of a tool, with the (exit status, output) of its exporter. self.rows are
        the cells of the table it printed."""
        commands, out, err = [], io.StringIO(), io.StringIO()

        def run(cmd, timeout, env=None):
            commands.append(cmd)
            return *export, 0.0

        more = [] if tool is conformance else ["--out", str(self.root.parent / "out"), "--cache", "/cache"]
        argv = [tool.__name__, "--models", "m", *np, "--work", str(self.root.parent / "work"), *more, *args]
        with mock.patch.object(tool, "run", run), mock.patch.object(sys, "argv", argv), \
                mock.patch.object(manifest, "runs", functools.partial(manifest.runs, root=self.root)), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as e:
            tool.main()
        self.rows = [line.strip("| ").split(" | ") for line in out.getvalue().splitlines()[2:]]
        return e.exception.code, err.getvalue(), commands

    def test_unknown_frontend(self):
        self.add("torch")
        for tool in (conformance, bench):
            with self.subTest(tool=tool.__name__):
                code, err, commands = self.main(tool, "--frontend", "tourch")
                self.assertEqual((code, commands), (2, []))
                self.assertIn("error: unknown frontend 'tourch'; known: torch", err)

    def test_exporter_and_interpreter(self):
        self.add("torch")
        self.add("other", python='"venv2"')
        python = self.program("python2")
        for tool in (conformance, bench):
            with self.subTest(tool=tool.__name__), mock.patch.dict(os.environ, {"DHIR_PYTHON_VENV2": python}):
                _, _, commands = self.main(tool)
                self.assertEqual(commands[0][:4], [sys.executable, str(self.root / "torch" / "export.py"), "--model",
                                                   "m"])
                _, _, commands = self.main(tool, "--frontend", "other")
                self.assertEqual(commands[0][:4], [python, str(self.root / "other" / "export.py"), "--model",
                                                   "m"])

    def test_defaults(self):
        """The rank counts, and where bench.py exports to: the directories the hand-written tests use."""
        for fe in ("torch", "onnx"):
            self.add(fe)
        _, _, commands = self.main(bench, np=())
        self.assertEqual([row[2] for row in self.rows], ["1", "2", "4"])
        self.assertEqual(commands[0][-1], "/cache/m")
        _, _, commands = self.main(bench, "--frontend", "onnx")
        self.assertEqual(commands[0][-1], "/cache/m_onnx")
        ap = argparse.ArgumentParser()
        with mock.patch.object(manifest, "runs", side_effect=SystemExit) as runs, \
                mock.patch.object(sys, "argv", ["conformance.py", "--models", "m", "--work", "w"]), \
                self.assertRaises(SystemExit):
            conformance.main()
        _, args, default_np = runs.call_args.args
        self.assertEqual([r.np for r in manifest.runs(ap, args, default_np, root=self.root)], [[4]])

    def test_rank_counts(self):
        self.add("torch")
        for tool in (conformance, bench):
            with self.subTest(tool=tool.__name__):
                code, err, _ = self.main(tool, np=("--np", "2,x"))
                self.assertEqual(code, 2)
                self.assertIn("--np '2,x' is not a list of positive integers", err)
        self.main(bench, np=("--np", "2, 4,"))
        self.assertEqual([row[2] for row in self.rows], ["2", "4"])

    def test_exporter_that_writes_nothing(self):
        self.add("torch")
        for tool in (conformance, bench):
            with self.subTest(tool=tool.__name__):
                code, _, commands = self.main(tool, export=(0, ""))
                self.assertEqual((code, len(commands)), (1, 1))
                self.assertIn("EXPORT FAILED", self.rows[0])
        self.assertIn("the exporter wrote no m.json", (self.root.parent / "out" / "summary.csv").read_text())

    def test_cache_dirs(self):
        self.assertEqual([bench.cache_dir(fe, "mlp") for fe in ("torch", "onnx", "other")],
                         ["mlp", "mlp_onnx", "other/mlp"])


if __name__ == "__main__":
    unittest.main()
