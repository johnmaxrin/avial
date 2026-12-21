"""frontends/common/bench.py and bench_variance.py, without running a model."""
import csv
import io
import os
import pathlib
import shutil
import statistics
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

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


class GitSha(unittest.TestCase):
    """bench.py calls git_sha() for the summary's environment block, once every run is done."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_outside_a_work_tree(self):
        # Keep git from finding a work tree above the temporary directory (TMPDIR inside a checkout).
        ceiling = {"GIT_CEILING_DIRECTORIES": str(self.dir.parent)}
        with mock.patch.object(bench, "REPO", self.dir), mock.patch.dict(os.environ, ceiling):
            self.assertEqual(bench.git_sha(), "unknown")

    def test_without_git(self):
        with mock.patch.dict(os.environ, {"PATH": str(self.dir)}):
            self.assertEqual(bench.git_sha(), "unknown")

    @unittest.skipUnless(shutil.which("git"), "no git")
    def test_dirty_means_a_changed_tracked_file(self):
        def git(*args):
            subprocess.run(["git", "-C", str(self.dir), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                           check=True, capture_output=True)

        git("init", "-q")
        (self.dir / "f").write_text("1\n")
        git("add", "f")
        git("commit", "-qm", "c")
        with mock.patch.object(bench, "REPO", self.dir):
            sha = bench.git_sha()
            self.assertRegex(sha, r"^[0-9a-f]{4,}$")
            (self.dir / "untracked").write_text("x\n")
            self.assertEqual(bench.git_sha(), sha)
            (self.dir / "f").write_text("2\n")
            self.assertEqual(bench.git_sha(), sha + "-dirty")


@unittest.skipUnless(hasattr(os, "sched_setaffinity"), "no CPU affinity on this platform")
class CpuInfo(unittest.TestCase):
    """cpu_info() and binding() must go by the CPUs the process may use, not by the host's."""

    def test_one_usable_cpu(self):
        cpu = min(os.sched_getaffinity(0))
        code = (f"import os, sys; os.sched_setaffinity(0, {{{cpu}}}); sys.path.insert(0, {str(COMMON)!r}); "
                "import bench; m, cores, hw = bench.cpu_info(); print(cores, hw); "
                "print(bench.binding('openmpi', 2, 2, cores, hw, 'auto')[1])")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
        self.assertEqual(out.splitlines(), ["1 1", "unbound, oversubscribed"])

    def test_cpu_list(self):
        self.assertEqual(bench.cpu_list({0, 1, 2, 3, 8, 10, 11}), "0-3,8,10-11")


if __name__ == "__main__":
    unittest.main()
