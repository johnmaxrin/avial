"""frontends/common/bench_variance.py: grouping the summary.csv rows of several bench.py runs, the statistics of
each group, the failed count, and directories without a summary.csv."""
import csv
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = REPO / "frontends" / "common" / "bench_variance.py"
FIELDS = "model,frontend,ranks,threads,status,per_call_ms,first_call_ms,speedup,mpi_share,binding,batch,notes"
HEADER = ("| model | frontend | ranks | threads | runs | per call mean (ms) | min (ms) | max (ms) | CV (%) | "
          "first call mean (ms) | MPI share mean | failed |")


class BenchVariance(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_dir(self, name, *rows):
        """A bench.py --out directory whose summary.csv has these rows (model,frontend,ranks,threads,status,
        per_call_ms,first_call_ms,mpi_share)."""
        d = self.dir / name
        d.mkdir()
        lines = [FIELDS]
        for model, frontend, ranks, threads, status, per_call, first, share in rows:
            lines.append(f"{model},{frontend},{ranks},{threads},{status},{per_call},{first},,{share},,6,")
        (d / "summary.csv").write_text("\n".join(lines) + "\n")
        return d

    def bench_variance(self, *dirs, csv_out=None):
        args = [sys.executable, str(SCRIPT), "--title", "runs", *map(str, dirs)]
        if csv_out:
            args += ["--csv", str(csv_out)]
        return subprocess.run(args, capture_output=True, text=True, timeout=60)

    def table(self, stdout):
        return [line for line in stdout.splitlines() if line.startswith("| ")][1:]

    def test_groups_and_statistics(self):
        a = self.run_dir("a", ("mlp", "torch", 10, 1, "PASS", 1.0, 10, 0.5), ("mlp", "torch", 2, 1, "PASS", 2.0, 20, ""),
                         ("resnet18", "onnx", 1, 1, "FAIL", "", "", ""), ("mlp", "torch", 2, 2, "PASS", 0, 1, ""))
        b = self.run_dir("b", ("mlp", "torch", 10, 1, "PASS", 3.0, 30, 0.25),
                         ("mlp", "torch", 2, 1, "COMPILE FAILED", "", "", ""), ("mlp", "torch", 2, 2, "PASS", 0, 1, ""))
        csv_out = self.dir / "variance.csv"
        r = self.bench_variance(a, b, csv_out=csv_out)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stderr, "")
        self.assertTrue(r.stdout.startswith("## runs\n\nRuns: 2.\n\n" + HEADER + "\n"), r.stdout)
        # Sorted by model, frontend, then ranks and threads as numbers (10 after 2). The CV needs 2 runs and a mean
        # above 0; a group whose runs all failed has only its failed count.
        self.assertEqual(self.table(r.stdout), [
            "| mlp | torch | 2 | 1 | 1 | 2.0000 | 2.0000 | 2.0000 | - | 20.000 | - | 1 |",
            "| mlp | torch | 2 | 2 | 2 | 0.0000 | 0.0000 | 0.0000 | - | 1.000 | - | 0 |",
            "| mlp | torch | 10 | 1 | 2 | 2.0000 | 1.0000 | 3.0000 | 70.7 | 20.000 | 0.375 | 0 |",
            "| resnet18 | onnx | 1 | 1 | 0 | - | - | - | - | - | - | 1 |",
        ])
        with open(csv_out, newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(list(rows[0]), ["model", "frontend", "ranks", "threads", "runs", "per_call_mean_ms",
                                         "per_call_min_ms", "per_call_max_ms", "cv_percent", "first_call_mean_ms",
                                         "mpi_share_mean", "failed"])
        self.assertEqual(rows[2], {"model": "mlp", "frontend": "torch", "ranks": "10", "threads": "1", "runs": "2",
                                   "per_call_mean_ms": "2.0000", "per_call_min_ms": "1.0000",
                                   "per_call_max_ms": "3.0000", "cv_percent": "70.7", "first_call_mean_ms": "20.000",
                                   "mpi_share_mean": "0.375", "failed": "0"})
        self.assertEqual(rows[3]["per_call_mean_ms"], "")

    def test_missing_and_empty_directories_are_skipped(self):
        a = self.run_dir("a", ("mlp", "torch", 1, 1, "PASS", 1.5, 3, 0.1))
        (self.dir / "empty").mkdir()
        r = self.bench_variance(a, self.dir / "empty", self.dir / "missing")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stderr.splitlines(), [f"bench_variance.py: warning: no summary.csv in {self.dir / 'empty'}",
                                                 f"bench_variance.py: warning: no summary.csv in {self.dir / 'missing'}"])
        self.assertIn("Runs: 1.", r.stdout)
        self.assertEqual(self.table(r.stdout), ["| mlp | torch | 1 | 1 | 1 | 1.5000 | 1.5000 | 1.5000 | - | 3.000 | "
                                                "0.100 | 0 |"])

    def test_no_summary_at_all_is_an_error(self):
        (self.dir / "empty").mkdir()
        r = self.bench_variance(self.dir / "empty", self.dir / "missing")
        self.assertEqual(r.returncode, 1)
        self.assertIn("bench_variance.py: error: no summary.csv in any of the directories given", r.stderr)
        self.assertEqual(r.stdout, "")

    def test_summary_without_rows(self):
        d = self.run_dir("header")
        r = self.bench_variance(d)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Runs: 1.", r.stdout)
        self.assertEqual(self.table(r.stdout), [])


if __name__ == "__main__":
    unittest.main()
