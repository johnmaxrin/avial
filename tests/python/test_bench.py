"""frontends/common/bench.py and bench_variance.py, without running a model."""
import csv
import io
import pathlib
import statistics
import subprocess
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]
COMMON = REPO / "frontends" / "common"
sys.path.insert(0, str(COMMON))
import bench  # noqa: E402


class SummaryPrecision(unittest.TestCase):
    """Per-call times of a small model (mlp: microseconds) must reach bench_variance.py unrounded."""

    TIMES = [0.0004, 0.0009, 0.0011]  # ms per call, as the driver prints them

    def test_summary_row_keeps_full_precision(self):
        row = bench.summary_row("mlp", "torch", 1, 1, "PASS", 6, 0.0004, 5.0, 0.1, "", "")
        self.assertEqual(row["per_call_ms"], "0.0004")
        self.assertEqual(row["first_call_ms"], "5.0")
        failed = bench.summary_row("mlp", "torch", 1, 1, "FAIL", 6)
        self.assertEqual((failed["per_call_ms"], failed["first_call_ms"]), ("", ""))

    def test_variance_of_small_times(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = []
            for i, t in enumerate(self.TIMES):
                d = pathlib.Path(tmp) / f"r{i}"
                d.mkdir()
                buf = io.StringIO()
                w = csv.DictWriter(buf, bench.SUMMARY_FIELDS, lineterminator="\n", extrasaction="ignore")
                w.writeheader()
                w.writerow(bench.summary_row("mlp", "torch", 1, 1, "PASS", 6, t, 5.0, 0.1, "", ""))
                (d / "summary.csv").write_text(buf.getvalue())
                dirs.append(str(d))
            out = subprocess.run([sys.executable, str(COMMON / "bench_variance.py"), "--title", "t", *dirs],
                                 capture_output=True, text=True, check=True).stdout
        cv = 100 * statistics.stdev(self.TIMES) / statistics.fmean(self.TIMES)
        self.assertEqual(f"{cv:.1f}", "45.1")
        self.assertIn("| mlp | torch | 1 | 1 | 3 | 0.0008 | 0.0004 | 0.0011 | 45.1 |", out)


if __name__ == "__main__":
    unittest.main()
