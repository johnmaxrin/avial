"""Tests of the Colab kit's scripts (tools/colab) that need no GPU, no MPI and no model."""
import json
import os
import pathlib
import shutil
import subprocess
import tarfile
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]


class KitCopy:
    """A copy of the parts of the checkout the kit uses, as a clone named `mycheckout` in HOME/, next to an
    unrelated HOME/results directory, with an mpirun that fails at once (the MPMD probe then takes no time)."""

    def __init__(self, tmp):
        self.home = pathlib.Path(tmp) / "home"
        self.checkout = self.home / "mycheckout"
        for part in ("tools/colab", "tests/tools", "tests/configs", "frontends/common"):
            shutil.copytree(REPO / part, self.checkout / part, ignore=shutil.ignore_patterns("__pycache__"))
        (self.home / "results").mkdir()
        self.precious = self.home / "results" / "precious.txt"
        self.precious.write_text("a week of benchmark results\n")
        bin_dir = pathlib.Path(tmp) / "bin"
        bin_dir.mkdir()
        (bin_dir / "mpirun").write_text("#!/bin/sh\nexit 1\n")
        (bin_dir / "mpirun").chmod(0o755)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("DHIR_")}
        self.env.update(PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", DHIR_MPI_IMPL="openmpi")

    def run(self, *cmd):
        return subprocess.run(cmd, cwd=self.home, env=self.env, capture_output=True, text=True, timeout=300)

    def run_gpu_checks(self, *args):
        return self.run("bash", str(self.checkout / "tools/colab/run_gpu_checks.sh"), *args)


class RunGpuChecksOutsideColab(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.kit = KitCopy(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_mock_run_stays_in_the_checkout(self):
        for _ in range(2):  # the second run empties the first one's results
            r = self.kit.run_gpu_checks("--mock", "--only", r"^d/mlp\.cpu1$")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(self.kit.precious.exists(), "deleted a results directory next to the checkout")
        self.assertEqual(sorted(p.name for p in self.kit.home.iterdir()), ["mycheckout", "results"])
        out = self.kit.checkout / "build" / "colab-checks"
        self.assertTrue((out / "gpu_report.txt").is_file())
        self.assertTrue((out / "gpu_logs.zip").is_file())
        self.assertIn("SKIP d/mlp.cpu1", (out / "gpu_report.txt").read_text())

    def test_real_run_needs_setup(self):
        r = self.kit.run_gpu_checks("--only", "^a/")
        self.assertEqual(r.returncode, 2)
        self.assertIn("run setup.sh first", r.stderr)
        self.assertTrue(self.kit.precious.exists())

    def test_foreign_results_directory_is_kept(self):
        r = self.kit.run("python3", str(self.kit.checkout / "tools/colab/gpu_checks.py"), "--root", str(self.kit.home),
                         "--mock", "--only", r"^d/mlp\.cpu1$")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("was not made by this script; not deleting it", r.stderr)
        self.assertTrue(self.kit.precious.exists())


class GpuChecksOnly(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.kit = KitCopy(self.tmp.name)
        self.kit.env["DHIR_COLAB"] = str(self.kit.home / "kit")

    def tearDown(self):
        self.tmp.cleanup()

    def test_regex_that_selects_nothing_fails(self):
        r = self.kit.run_gpu_checks("--mock", "--only", "d/mpl")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("--only 'd/mpl' selects no check", r.stderr)

    def test_bad_regex_fails_before_anything_runs(self):
        old = self.kit.home / "kit" / "results"
        old.mkdir(parents=True)
        (old / ".made-by-gpu-checks").touch()
        (old / "previous.log").write_text("the previous run\n")
        r = self.kit.run_gpu_checks("--mock", "--only", "(")
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("--only '(' is not a regular expression", r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertTrue((old / "previous.log").exists(), "the previous results were deleted")


@unittest.skipUnless(shutil.which("git"), "no git")
class MakeBundle(unittest.TestCase):
    """make_bundle.sh in a throwaway repository, with a model cache made by hand (--no-export)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        tmp = pathlib.Path(self.tmp.name)
        self.repo, self.caller, cache = tmp / "repo", tmp / "caller", tmp / "cache"
        (self.repo / "tools" / "colab").mkdir(parents=True)
        shutil.copy(REPO / "tools" / "colab" / "make_bundle.sh", self.repo / "tools" / "colab")
        git = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run([*git, "init", "-q"], check=True)
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-qm", "init"], check=True)
        self.caller.mkdir()
        # mlp: one input and one output, and an input left by an older export with two; transformer_block: no input.
        for model, n_in in (("mlp", 1), ("resnet18", 1), ("transformer_block", 0)):
            d = cache / model
            d.mkdir(parents=True)
            (d / f"{model}.mlir").write_text("// mlir\n")
            meta = {"function": model, "inputs": [{"shape": [2], "dtype": "float32"}] * n_in,
                    "outputs": [{"shape": [2], "dtype": "float32"}]}
            (d / f"{model}.json").write_text(json.dumps(meta))
            for f in [f"{model}.in{i}.bin" for i in range(n_in)] + [f"{model}.expected0.bin"]:
                (d / f).write_bytes(b"12345678")
        (cache / "mlp" / "mlp.in1.bin").write_bytes(b"stale")
        self.env = dict(os.environ, DHIR_MODEL_CACHE=str(cache))

    def tearDown(self):
        self.tmp.cleanup()

    def run_script(self, *args):
        return subprocess.run(["bash", str(self.repo / "tools" / "colab" / "make_bundle.sh"), *args],
                              cwd=self.caller, env=self.env, capture_output=True, text=True, timeout=120)

    def test_help_is_the_comment(self):
        r = self.run_script("-h")
        self.assertEqual(r.returncode, 0)
        self.assertTrue(all(line.startswith("#") for line in r.stdout.splitlines()), r.stdout)

    def test_bundle(self):
        r = self.run_script("--no-export", "-o", "out")
        self.assertEqual(r.returncode, 0, r.stderr)
        bundles = list((self.caller / "out").glob("dhir-bundle-*.tar.gz"))
        self.assertEqual(len(bundles), 1, "the bundle is not in the caller's out/")
        self.assertFalse((self.repo / "out").exists())
        with tarfile.open(bundles[0]) as tar:
            names = tar.getnames()
        self.assertEqual(sorted(n for n in names if n.startswith("models/mlp/")),
                         ["models/mlp/mlp.expected0.bin", "models/mlp/mlp.in0.bin", "models/mlp/mlp.json",
                          "models/mlp/mlp.mlir"])
        self.assertIn("models/transformer_block/transformer_block.expected0.bin", names)


if __name__ == "__main__":
    unittest.main()
