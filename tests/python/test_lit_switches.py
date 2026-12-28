"""tests/lit.cfg.py's switches for the generated tests, -Dzoo=1 and -Dfrontends, on a small suite that uses this
lit.cfg.py: which tests a run finds, which frontends' interpreters it probes, and the values it rejects. The
interpreters are scripts that log what they are asked to import, so no framework is needed. DHIR_TEST_LIT is the
command that runs lit (default: the lit on PATH)."""
import os
import pathlib
import re
import shlex
import subprocess
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]
LIT = shlex.split(os.environ.get("DHIR_TEST_LIT", "lit"))
# Fails for a module whose name has "missing" in it.
PYTHON = '#!/bin/sh\necho "$0: $2" >> "$(dirname "$0")/log"\ncase "$2" in *missing*) exit 1;; esac\n'


class Switches(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = pathlib.Path(self.tmp.name)
        self.suite = self.repo / "tests"
        self.suite.mkdir()
        for name in ("lit.cfg.py", "configs", "tools"):
            (self.suite / name).symlink_to(REPO / "tests" / name)
        (self.repo / "requirements.txt").write_text("")
        for name, python, probe in (("torch", "default", "torch"), ("onnx", "default", "onnx"),
                                    ("own", "venv2", "own_module"), ("broken", "venv2b", "missing_module")):
            d = self.repo / "frontends" / name
            d.mkdir(parents=True)
            (d / "export.py").write_text("")
            (d / "frontend.toml").write_text(
                f'name = "{name}"\ndescription = "x"\nrequirements = "requirements.txt"\nprobe = ["{probe}"]\n'
                f'golden = "torch"\npython = "{python}"\n')
            self.add_test(f"linalg/zoo/{name}/a_{name}.test", f"tier2, zoo, frontend-{name}")
        (self.repo / "frontends" / "common").symlink_to(REPO / "frontends" / "common")
        self.add_test("linalg/plain.test", "tier0")
        self.add_test("linalg/plain_model.test", "tier2, torch")
        for name in ("python", "python2", "python3x"):
            (self.repo / name).write_text(PYTHON)
            (self.repo / name).chmod(0o755)

    def add_test(self, path, requires, run="true"):
        file = self.suite / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(f"# REQUIRES: {requires}\n# RUN: {run}\n")

    def lit(self, *args, path="", **env):
        """(exit status, output) of lit on the suite, or on path in it."""
        env = {k: v for k, v in {**os.environ, "DHIR_MPI_IMPL": "openmpi", "DHIR_TEST_OUTPUT": str(self.repo / "out"),
                                 "DHIR_PYTHON": str(self.repo / "python"), "DHIR_PYTHON_VENV2": str(self.repo /
                                                                                                   "python2"),
                                 "CI": None, "DHIR_EXPECT_MPI_IMPL": None, **env}.items() if v is not None}
        r = subprocess.run([*LIT, *args, str(self.suite / path)], env=env, text=True, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=120)
        return r.returncode, r.stdout

    def found(self, *args, **kwargs):
        """The names of the tests a run finds."""
        code, out = self.lit("--show-tests", *args, **kwargs)
        self.assertEqual(code, 0, out)
        return re.findall(r":: .*?(\w+)\.test", out)

    def outcomes(self, *args, **kwargs):
        """{test: outcome} of a run, and its output."""
        code, out = self.lit("-v", *args, **kwargs)
        return {t: o for o, t in re.findall(r"^(\w+): DHIR :: .*?(\w+)\.test", out, re.MULTILINE)}, out

    def probed(self):
        """The imports tried, as (interpreter, modules)."""
        log = self.repo / "log"
        lines = log.read_text().splitlines() if log.exists() else []
        log.unlink(missing_ok=True)
        return [(line.split(": ")[0].rsplit("/", 1)[1], line.split("import ")[1]) for line in lines]

    def test_left_out_by_default(self):
        self.assertEqual(self.found("-Dtiers=0,1,2,3"), ["plain", "plain_model"])
        code, out = self.lit("-Dtiers=0,1,2,3", path="linalg/zoo")
        self.assertIn("did not discover any tests", out)

    def test_zoo_adds_the_default_frontends(self):
        self.assertEqual(self.found("-Dtiers=0,1,2,3", "-Dzoo=1"), ["plain", "plain_model", "a_onnx", "a_torch"])
        self.assertEqual(self.found("-Dtiers=0,1,2,3", "-Dzoo=0"), ["plain", "plain_model"])

    def test_frontends(self):
        self.assertEqual(self.found("-Dtiers=2", "-Dzoo=1", "-Dfrontends=own, torch", path="linalg/zoo"),
                         ["a_own", "a_torch"])
        self.assertEqual(self.found("-Dtiers=2", "-Dfrontends=own"), ["plain", "plain_model"])

    def test_unselected_tiers_stay_left_out(self):
        self.add_test("linalg/zoo/torch/real_size.test", "tier5, zoo, frontend-torch")
        self.assertNotIn("real_size", self.found("-Dtiers=2", "-Dzoo=1"))
        self.assertEqual(self.found("-Dtiers=5", "-Dzoo=1"), ["real_size"])

    def test_file_names_shared_with_other_tests(self):
        """lit leaves tests out by file name, so this would leave out both."""
        self.add_test("linalg/a_own.test", "tier2")
        code, out = self.lit("--show-tests", "-Dtiers=2")
        self.assertNotEqual(code, 0)
        self.assertIn("tests this run leaves out and tests it runs share a file name: a_own.test", out)

    def test_bad_values(self):
        for args, message in ((["-Dzoo=yes"], "bad zoo='yes': expected 0 or 1"),
                              (["-Dfrontends=nonexistent"], "bad frontends='nonexistent': expected a comma-separated "
                                                            "subset of broken,onnx,own,torch"),
                              (["-Dzoo=1", "-Dfrontends=torch,nonexistent"], "bad frontends='torch,nonexistent'"),
                              (["-Dzoo=1", "-Dfrontends="], "bad frontends=''")):
            with self.subTest(args=args):
                code, out = self.lit(*args)
                self.assertNotEqual(code, 0)
                self.assertIn(f"fatal: {message}", out)

    def test_probes(self):
        """Tier 0 probes nothing. A run without the generated tests probes what the hand-written ones need, as before;
        one with them also the selected frontends, each with its own interpreter."""
        torch, onnx = ("python", "torch, torch_mlir"), ("python", "onnx, onnxscript")
        for args, probes in ((["-Dtiers=0", "-Dzoo=1"], []), (["-Dtiers=2"], [torch, onnx]),
                             (["-Dtiers=2", "-Dfrontends=own"], [torch, onnx]),
                             (["-Dtiers=2", "-Dzoo=1"], [torch, onnx, ("python", "torch"), ("python", "onnx")]),
                             (["-Dtiers=2", "-Dzoo=1", "-Dfrontends=own"], [torch, onnx, ("python2", "own_module")])):
            with self.subTest(args=args):
                self.lit("--show-tests", *args)
                self.assertEqual(self.probed(), probes)

    def test_features_and_interpreters(self):
        self.add_test("linalg/zoo/own/b_own.test", "tier2, zoo, frontend-own", "echo %python_venv2b %python_venv2 %python > %t")
        args = ["-Dtiers=2", "-Dzoo=1", "-Dfrontends=torch,own,broken"]
        outcomes, out = self.outcomes(*args, DHIR_PYTHON_VENV2B=str(self.repo / "python3x"))
        self.assertEqual({t: o for t, o in outcomes.items() if t != "plain"},
                         {"a_torch": "PASS", "a_own": "PASS", "b_own": "PASS", "plain_model": "PASS",
                          "a_broken": "UNSUPPORTED"}, out)
        self.assertEqual(next((self.repo / "out").rglob("b_own.test.tmp")).read_text(),
                         f"{self.repo / 'python3x'} {self.repo / 'python2'} {self.repo / 'python'}\n")

    def test_unset_interpreter(self):
        """It makes the tests of a selected frontend UNSUPPORTED, in CI it is an error; of another one, nothing."""
        for ci in (None, "true"):
            code, out = self.lit("--show-tests", "-Dtiers=2", "-Dpython_tools=1", "-Dzoo=1", "-Dfrontends=torch",
                                 CI=ci, DHIR_PYTHON_VENV2=None)
            self.assertEqual(code, 0, out)
            self.assertNotIn("VENV", out)
        outcomes, out = self.outcomes("-Dtiers=2", "-Dzoo=1", "-Dfrontends=own", DHIR_PYTHON_VENV2=None)
        self.assertEqual(outcomes["a_own"], "UNSUPPORTED")
        self.assertIn("own_module not importable by $DHIR_PYTHON_VENV2 (not set) (", out)

    def test_why_a_module_is_missing(self):
        (self.repo / "python2").write_text(
            "#!/bin/sh\necho 'Traceback:' >&2\necho 'ImportError: libx.so' >&2\nexit 1\n")
        args = ["--show-tests", "-Dtiers=2", "-Dpython_tools=1", "-Dzoo=1", "-Dfrontends=own"]
        self.assertIn("own_module not importable by " + str(self.repo / "python2") + " (ImportError: libx.so): tests",
                      self.lit(*args)[1])
        code, out = self.lit(*args, CI="true")
        self.assertNotEqual(code, 0)
        self.assertIn(" in CI: ImportError: libx.so", out)

    def test_names_the_frontends_it_leaves_out(self):
        _, out = self.lit("--show-tests", "-Dtiers=2", "-Dzoo=1")
        self.assertIn("generated tests of: torch, onnx; not of: broken, own (-Dfrontends)", out)
        self.assertNotIn("generated tests of", self.lit("--show-tests", "-Dtiers=2")[1])

    def test_ci_needs_the_selected_frontends_only(self):
        """In CI (python_tools: without mpirun or FileCheck), a missing module of a selected frontend is an error; the
        torch and onnx ones are needed unless other frontends' generated tests are asked for."""
        (self.repo / "python").write_text(PYTHON.replace("missing", "onnx"))
        ci = ["--show-tests", "-Dtiers=2", "-Dpython_tools=1"]
        for args, message in (([], "onnx, onnxscript not importable"),
                              (["-Dfrontends=torch"], "onnx, onnxscript not importable"),
                              (["-Dzoo=1"], "onnx, onnxscript not importable"),
                              (["-Dzoo=1", "-Dfrontends=torch"], None),
                              (["-Dzoo=1", "-Dfrontends=own"], None),
                              (["-Dzoo=1", "-Dfrontends=broken"],
                               "missing_module not importable by $DHIR_PYTHON_VENV2B")):
            with self.subTest(args=args):
                code, out = self.lit(*ci, *args, CI="true")
                fatal = re.search(r"fatal: (.*)", out)
                self.assertEqual(code == 0, message is None, out)
                self.assertEqual(bool(fatal), message is not None, out)
                if message:
                    self.assertIn(message, fatal[1])


if __name__ == "__main__":
    unittest.main()
