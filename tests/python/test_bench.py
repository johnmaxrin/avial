"""frontends/common/bench.py, without running a model: the driver output it reads, the tables and summary rows it
writes, the mpirun binding and OpenMP wait policy, the kernel flags, the environment block (git, CPUs, flags), and the
hand-off of times to bench_variance.py."""
import argparse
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
        git("commit", "--no-gpg-sign", "-qm", "c")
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


PROFILED_RUN = """noise before the tables
DHIR_PROF,rank=1,node=node1,type=CPU,send_n=2,send_ms=0.5,mpi_ms=1.0,wall_ms=4.0
DHIR_PROF,rank=0,node=node0,type=CPU,send_n=0,mpi_ms=2.0,wall_ms=4.0,odd,note=a=b
DHIR_BENCH,rank=0,first_ms=5.0,mean_ms=1.25,min_ms=1.0,max_ms=1.5
DHIR_BENCH,rank=1,first_ms=6.0,mean_ms=1.5,min_ms=1.2,max_ms=1.8
DHIR_BENCH_MAX,first_ms=6.0,mean_ms=1.5,min_ms=1.2,max_ms=1.8
PASS
"""


class DriverOutput(unittest.TestCase):
    """The DHIR_PROF and DHIR_BENCH lines a benchmark driver prints, and the tables made from them."""

    def test_parse_output(self):
        prof, bench_lines, top = bench.parse_output(PROFILED_RUN)
        self.assertEqual(sorted(prof), [0, 1])
        self.assertEqual(prof[1], {"rank": "1", "node": "node1", "type": "CPU", "send_n": "2", "send_ms": "0.5",
                                   "mpi_ms": "1.0", "wall_ms": "4.0"})
        self.assertEqual(prof[0]["note"], "a=b")  # split at the first '='; a field without one is skipped
        self.assertNotIn("odd", prof[0])
        self.assertEqual(bench_lines[1], {"rank": "1", "first_ms": "6.0", "mean_ms": "1.5", "min_ms": "1.2",
                                          "max_ms": "1.8"})
        self.assertEqual(top, {"first_ms": "6.0", "mean_ms": "1.5", "min_ms": "1.2", "max_ms": "1.8"})
        self.assertEqual(bench.parse_output("no tables\n"), ({}, {}, {}))

    def test_pass_line(self):
        self.assertTrue(bench.PASS_LINE.search(PROFILED_RUN))
        self.assertTrue(bench.PASS_LINE.search("x\nPASS\r\n"))
        self.assertFalse(bench.PASS_LINE.search("PASSED\n"))
        self.assertFalse(bench.PASS_LINE.search(" PASS\n"))

    def test_mpi_share(self):
        prof, _, _ = bench.parse_output(PROFILED_RUN)
        self.assertEqual(bench.mpi_share(prof), 0.375)  # mean of 2/4 and 1/4
        self.assertIsNone(bench.mpi_share({0: {"mpi_ms": "1", "wall_ms": "0"}}))
        self.assertIsNone(bench.mpi_share({}))

    def test_rank_rows_and_tables(self):
        prof, bench_lines, _ = bench.parse_output(PROFILED_RUN)
        rows = bench.rank_rows(prof, bench_lines)
        self.assertEqual([r["rank"] for r in rows], [0, 1])
        self.assertEqual(list(rows[0]), bench.RANK_FIELDS)
        self.assertEqual((rows[0]["mpi_ms"], rows[0]["recv_n"], rows[0]["mean_ms"]), ("2.0", "", "1.25"))
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "mlp_torch_np2_t1"
            bench.write_run_tables(path, "mlp", "a note", rows)
            md = (path.with_suffix(".md")).read_text().splitlines()
            self.assertEqual(md[:6], ["# mlp", "", "a note", "", bench.TABLE_HEADER, "|" + "---|" * 13])
            self.assertTrue(md[6].startswith("| 0 | node0 | CPU | 0,  | "), md[6])
            self.assertTrue(md[6].endswith(" | 4.0 | 1.250 |"), md[6])
            self.assertTrue(md[7].startswith("| 1 | node1 | CPU | 2, 0.5 | "), md[7])
            with open(path.with_suffix(".csv"), newline="") as f:
                table = list(csv.DictReader(f))
            self.assertEqual([r["rank"] for r in table], ["0", "1"])
            self.assertEqual(table[1]["max_ms"], "1.8")

    def test_gpu_memcpy(self):
        self.assertEqual(bench.gpu_memcpy({"gpu_memcpy_n": "n/a", "gpu_memcpy_ms": "n/a"}), "n/a")
        self.assertEqual(bench.gpu_memcpy({"gpu_memcpy_n": "3", "gpu_memcpy_ms": "0.1"}), "3, 0.1")


class Binding(unittest.TestCase):
    """binding(impl, ranks, threads, cores, hardware threads, mode) on a host of 4 cores and 8 hardware threads."""

    def test_open_mpi(self):
        self.assertEqual(bench.binding("openmpi", 2, 2, 4, 8, "auto"),
                         (["--map-by", "slot:PE=2", "--bind-to", "core"], "2 core(s)/rank", False))
        self.assertEqual(bench.binding("openmpi", 4, 2, 4, 8, "auto"),
                         (["--use-hwthread-cpus", "--map-by", "slot:PE=2", "--bind-to", "hwthread"],
                          "2 hw thread(s)/rank (SMT)", False))

    def test_mpich(self):
        self.assertEqual(bench.binding("mpich", 2, 2, 4, 8, "auto"), (["-bind-to", "core:2"], "2 core(s)/rank", False))
        self.assertEqual(bench.binding("mpich", 4, 2, 4, 8, "auto"),
                         (["-bind-to", "hwthread:2"], "2 hw thread(s)/rank (SMT)", False))

    def test_oversubscribed(self):
        self.assertEqual(bench.binding("openmpi", 4, 4, 4, 8, "auto"),
                         (["--oversubscribe", "--bind-to", "none"], "unbound, oversubscribed", True))
        self.assertEqual(bench.binding("mpich", 9, 1, 4, 8, "auto"), (["-bind-to", "none"], "unbound, oversubscribed",
                                                                       True))

    def test_never_bound(self):
        self.assertEqual(bench.binding("openmpi", 1, 1, 4, 8, "none"),
                         (["--oversubscribe", "--bind-to", "none"], "unbound", False))
        self.assertEqual(bench.binding("mpich", 4, 4, 4, 8, "none"), (["-bind-to", "none"], "unbound, oversubscribed",
                                                                       True))


class WaitPolicy(unittest.TestCase):
    """wait_policy(ranks, threads, usable hardware threads, environment)."""

    def test_active_when_every_thread_has_a_cpu(self):
        for ranks, threads in ((1, 1), (1, 2), (2, 2), (4, 1), (1, 4)):
            with self.subTest(ranks=ranks, threads=threads):
                self.assertEqual(bench.wait_policy(ranks, threads, 4, {}), "active")

    def test_passive_when_threads_share_cpus(self):
        for ranks, threads in ((3, 2), (4, 2), (5, 1), (1, 5)):
            with self.subTest(ranks=ranks, threads=threads):
                self.assertEqual(bench.wait_policy(ranks, threads, 4, {}), "passive")

    def test_the_environment_wins(self):
        self.assertEqual(bench.wait_policy(1, 2, 4, {"OMP_WAIT_POLICY": "passive"}), "passive")
        self.assertEqual(bench.wait_policy(4, 2, 4, {"OMP_WAIT_POLICY": "active"}), "active")
        self.assertEqual(bench.wait_policy(1, 2, 4, {"OMP_WAIT_POLICY": ""}), "active")


class KernelFlags(unittest.TestCase):
    """What bench.py compiles the kernels with, and records."""

    def flags(self, value, flag=None):
        env = {k: v for k, v in os.environ.items() if k != "DHIR_KERNEL_OPT"}
        with mock.patch.dict(os.environ, env if value is None else {**env, "DHIR_KERNEL_OPT": value}, clear=True):
            return bench.kernel_flags(flag)

    def test_default_comes_from_env_sh(self):
        self.assertEqual(self.flags(None), "-O2")

    def test_overrides(self):
        self.assertEqual(self.flags("-O3 -march=native"), "-O3 -march=native")
        self.assertEqual(self.flags(""), "")
        self.assertEqual(self.flags("-O3", "-O0"), "-O0")
        self.assertEqual(self.flags("-O3", ""), "")


class Environment(unittest.TestCase):
    """The summary's environment block."""

    def block(self, kernel_opt="-O2", env=None):
        args = argparse.Namespace(threads="1,2", bind="auto", warmup=2, iters=10)
        return bench.environment(args, "abc1234", ("A CPU", 2, 4, {0, 1, 2, 3}), ("openmpi", "mpirun", "5.0"),
                                 kernel_opt, env or {})

    def test_kernel_flags(self):
        self.assertIn("- kernel flags: -O2", self.block())
        self.assertIn("- kernel flags: -O3 -march=native", self.block("-O3 -march=native"))
        self.assertIn("- kernel flags: none (unoptimized)", self.block(""))

    def test_wait_policy(self):
        self.assertIn("- OpenMP wait policy: active where ranks x threads <= the 4 usable hardware threads, else "
                      "passive; per run below", self.block())
        forced = self.block(env={"OMP_WAIT_POLICY": "passive"})
        self.assertIn("- OpenMP wait policy: from the environment; per run below", forced)
        self.assertTrue(any("environment: OMP_WAIT_POLICY=passive, OMP_PROC_BIND=unset" in line for line in forced))

    def test_min_work(self):
        self.assertIn("- task-parallel-min-work: dhir-opt's default", self.block())
        self.assertIn("- task-parallel-min-work: 4096 (DHIR_TASK_PARALLEL_MIN_WORK)",
                      self.block(env={"DHIR_TASK_PARALLEL_MIN_WORK": "4096"}))
        self.assertIn("- task-parallel-min-work: as in DHIR_PIPELINE (--lower-to-llvm)",
                      self.block(env={"DHIR_TASK_PARALLEL_MIN_WORK": "4096", "DHIR_PIPELINE": "--lower-to-llvm"}))

    def test_distribute_min_work(self):
        self.assertIn("- distribute-min-work: dhir-opt's default", self.block())
        block = self.block(env={"DHIR_DISTRIBUTE_MIN_WORK": "1000"})
        self.assertIn("- distribute-min-work: 1000 (DHIR_DISTRIBUTE_MIN_WORK)", block)
        self.assertIn("- task-parallel-min-work: dhir-opt's default", block)
        self.assertIn("- distribute-min-work: as in DHIR_PIPELINE (--lower-to-llvm)",
                      self.block(env={"DHIR_DISTRIBUTE_MIN_WORK": "1000", "DHIR_PIPELINE": "--lower-to-llvm"}))

    def test_git_cpu_and_mpi(self):
        block = self.block()
        self.assertIn("- git: abc1234", block)
        self.assertIn("- MPI: openmpi, 5.0 (mpirun)", block)
        self.assertTrue(any(line.startswith("- CPU: A CPU; 2 physical cores, 4 hardware threads usable (affinity: 0-3;")
                            for line in block))


class Formatting(unittest.TestCase):
    def test_fnum(self):
        self.assertEqual(bench.fnum(1.23456), "1.235")
        self.assertEqual(bench.fnum("2"), "2.000")
        self.assertEqual(bench.fnum(0.00004, 4), "0.0000")
        for x in ("", None, "n/a"):
            with self.subTest(x=x):
                self.assertEqual(bench.fnum(x), str(x))

    def test_summary_row(self):
        row = bench.summary_row("mlp", "torch", 2, 1, "PASS", 6, 0.0004, 5, 0.12345, "1 core(s)/rank", "a note",
                                "active")
        self.assertEqual(row, {"model": "mlp", "frontend": "torch", "ranks": 2, "threads": 1, "status": "PASS",
                               "per_call_ms": "0.0004", "first_call_ms": "5.0", "per_call_raw": 0.0004,
                               "speedup": "", "mpi_share": "0.123", "binding": "1 core(s)/rank",
                               "wait_policy": "active", "batch": 6, "notes": "a note"})
        self.assertTrue(set(bench.SUMMARY_FIELDS) <= set(row))
        failed = bench.summary_row("mlp", "torch", 2, 1, "COMPILE FAILED", notes="error: x")
        self.assertEqual((failed["per_call_ms"], failed["mpi_share"], failed["notes"]), ("", "", "error: x"))

    def test_csv_list(self):
        self.assertEqual(bench.csv_list("1,2, 4,", "np"), [1, 2, 4])
        for text in ("", "0", "a,b", "-1", "1,0"):
            with self.subTest(text=text), self.assertRaises(SystemExit) as e:
                bench.csv_list(text, "np")
            self.assertEqual(e.exception.code, f"bench.py: error: --np {text!r} is not a list of positive integers")


if __name__ == "__main__":
    unittest.main()
