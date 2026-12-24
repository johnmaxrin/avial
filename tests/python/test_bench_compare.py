"""frontends/common/bench_compare.py: the timings of one model through several frontends side by side."""
import csv
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = REPO / "frontends" / "common" / "bench_compare.py"
sys.path.insert(0, str(SCRIPT.parent))
import bench_compare  # noqa: E402


class BenchCompare(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)

    def run_dir(self, name, *rows):
        """A bench.py --out directory whose summary.csv has these rows (model, frontend, ranks, threads, status, ms)."""
        d = self.dir / name
        d.mkdir()
        lines = ["model,frontend,ranks,threads,status,per_call_ms,first_call_ms"]
        (d / "summary.csv").write_text("\n".join(lines + [",".join(map(str, r)) + ",1" for r in rows]) + "\n")
        return d

    def compare(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True, timeout=60)

    def table(self, *args):
        r = self.compare(*args)
        self.assertEqual(r.returncode, 0, r.stderr)
        return [line for line in r.stdout.splitlines() if line.startswith("|")]

    def test_ratios_to_the_frontend_the_builders_belong_to(self):
        a = self.run_dir("a", ("mlp", "torch", 2, 1, "PASS", 1.0), ("mlp", "torch", 10, 1, "PASS", 4),
                         ("alone", "torch", 1, 1, "PASS", 4))
        b = self.run_dir("b", ("mlp", "torch", 2, 1, "PASS", 3.0), ("mlp", "tosa", 2, 1, "PASS", 3.0),
                         ("mlp", "onnx", 2, 1, "PASS", 1.0), ("mlp", "onnx", 10, 1, "PASS", 6))
        out = self.dir / "out.csv"
        self.assertEqual(self.table("--csv", out, a, b), [
            "| model | ranks | threads | torch (ms) | onnx (ms) | tosa (ms) | onnx / torch | tosa / torch |",
            "|---|---|---|---|---|---|---|---|",
            "| mlp | 2 | 1 | 2.0000 | 1.0000 | 3.0000 | 0.50 | 1.50 |",
            "| mlp | 10 | 1 | 4.0000 | 6.0000 | - | 1.50 | - |"])
        with out.open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([(r["frontend"], r["runs"], r["ratio"]) for r in rows],
                         [("torch", "2", "1.0"), ("onnx", "1", "0.5"), ("tosa", "1", "1.5"), ("torch", "1", "1.0"),
                          ("onnx", "1", "1.5")])

    def test_failed_runs(self):
        d = self.run_dir("d", ("mlp", "torch", 2, 1, "COMPILE FAILED", ""), ("mlp", "onnx", 2, 1, "PASS", 1.0),
                         ("max_dim", "torch", 2, 1, "PASS", 1.0), ("max_dim", "tosa", 2, 1, "FAIL", ""))
        self.assertEqual(self.table(d)[2:], ["| max_dim | 2 | 1 | 1.0000 | - | failed | - | - |",
                                             "| mlp | 2 | 1 | failed | 1.0000 | - | - | - |"])

    def test_partly_failed_runs(self):
        a = self.run_dir("a", ("mlp", "torch", 2, 1, "PASS", 1.0), ("mlp", "tosa", 2, 1, "PASS", 2.0))
        b = self.run_dir("b", ("mlp", "torch", 2, 1, "PASS", 1.0), ("mlp", "tosa", 2, 1, "FAIL", ""))
        out = self.dir / "out.csv"
        self.assertEqual(self.table("--csv", out, a, b)[2:], ["| mlp | 2 | 1 | 1.0000 | 2.0000 (1 failed) | 2.00 |"])
        with out.open(newline="") as f:
            self.assertEqual([(r["runs"], r["failed"]) for r in csv.DictReader(f)], [("2", "0"), ("1", "1")])

    def test_bad_registry(self):
        """An error that names the file, not a traceback."""
        def fail():
            raise bench_compare.frontends.RegistryError("x/frontend.toml: wrong")

        with mock.patch.object(bench_compare.frontends, "discover", fail), \
                mock.patch.object(sys, "argv", ["bench_compare.py", str(self.dir)]), self.assertRaises(SystemExit) as e:
            bench_compare.main()
        self.assertEqual(e.exception.code, "bench_compare.py: error: x/frontend.toml: wrong")

    def test_same_name_in_unrelated_frontends(self):
        """Two frontends with models of their own may both have a model of one name: those are not the same model."""
        d = self.run_dir("d", ("mlp", "torch", 1, 1, "PASS", 1.0), ("mlp", "another", 1, 1, "PASS", 1.0))
        r = self.compare(d)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "No model ran through several frontends."))

    def test_no_timings(self):
        r = self.compare(self.dir)
        self.assertEqual(r.returncode, 1)
        self.assertIn("no summary.csv in", r.stderr)
        self.assertIn("no timings", r.stderr)


if __name__ == "__main__":
    unittest.main()
