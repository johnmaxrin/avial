"""tools/colab/gpu_checks.py without a GPU or MPI: its options, the mpirun command lines of each config, the GPU
configs retargeted to another architecture, the results directory, what the mock GPU runtime's logs show wrong,
the cut-down output in the report, and the report and logs zip."""
import contextlib
import io
import os
import pathlib
import subprocess
import sys
import tempfile
import types
import unittest
import zipfile
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = REPO / "tools" / "colab" / "gpu_checks.py"
sys.path.insert(0, str(SCRIPT.parent))
import gpu_checks  # noqa: E402


def options(**kwargs):
    values = dict(only=None, mock=True, gpu_arch=None, iters=5, rounds=3, baseline=None, repo=REPO)
    values.update(kwargs)
    return types.SimpleNamespace(**values)


def bare_runner(impl="openmpi", mpmd=True, gpus=1, **kwargs):
    """A Runner whose constructor did not run (it probes mpirun and empties a results directory)."""
    r = object.__new__(gpu_checks.Runner)
    r.args = options(**kwargs)
    r.mpirun, r.mpi_impl, r.mpmd, r.gpus = "mpirun", impl, mpmd, gpus
    r.mpi_flags = ["--oversubscribe"] if impl == "openmpi" else []
    r.keep_on_gpu = "all"
    return r


class Options(unittest.TestCase):
    def run_script(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, timeout=60)

    def test_bad_gpu_arch(self):
        r = self.run_script("--gpu-arch", "sm61")
        self.assertEqual(r.returncode, 2)
        self.assertIn("--gpu-arch must be an NVIDIA architecture such as sm_61, not 'sm61'", r.stderr)

    def test_bad_regex(self):
        r = self.run_script("--only", "(")
        self.assertEqual(r.returncode, 2)
        self.assertIn("--only '(' is not a regular expression", r.stderr)

    def test_help(self):
        r = self.run_script("--help")
        self.assertEqual(r.returncode, 0)
        self.assertIn("The GPU checks of the Colab kit", r.stdout)

    def test_not_a_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = self.run_script("--root", tmp, "--repo", tmp, "--mock")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("is not a DHIR checkout (pass --repo)", r.stderr)

    def test_selected(self):
        r = bare_runner()
        self.assertTrue(r.selected("a/matmul_odd"))
        r.args.only = gpu_checks.re.compile("^d/mlp")
        self.assertTrue(r.selected("d/mlp.gpu1"))
        self.assertFalse(r.selected("a/mlp"))


class Launch(unittest.TestCase):
    def test_open_mpi(self):
        r = bare_runner(gpus=2)
        env = ["-x", "CUDA_VISIBLE_DEVICES=0"]
        self.assertEqual(r.launch("P", "gpu1", ["data"]), ["mpirun", "--oversubscribe", "-np", "1", *env, "P", "data"])
        # Two GPUs and MPMD: a GPU per rank.
        self.assertEqual(r.launch("P", "gpu2", []), ["mpirun", "--oversubscribe", "-np", "1", *env, "P", ":",
                                                     "-np", "1", "-x", "CUDA_VISIBLE_DEVICES=1", "P"])
        self.assertEqual(r.launch("P", "hetero", []), ["mpirun", "--oversubscribe", "-np", "1", *env, "P", ":",
                                                       "-np", "2", "-x", "CUDA_VISIBLE_DEVICES=", "P"])
        self.assertEqual(r.launch("P", "cpu3", []), ["mpirun", "--oversubscribe", "-np", "3", "-x",
                                                     "CUDA_VISIBLE_DEVICES=", "P"])

    def test_ranks_share_gpu_0(self):
        for r in (bare_runner(gpus=1), bare_runner(gpus=2, mpmd=False)):
            self.assertFalse(r.own_gpus(2))
            self.assertEqual(r.launch("P", "gpu2", []), ["mpirun", "--oversubscribe", "-np", "2", "-x",
                                                         "CUDA_VISIBLE_DEVICES=0", "P"])
        self.assertFalse(bare_runner(gpus=2).own_gpus(1))
        self.assertTrue(bare_runner(gpus=2).own_gpus(2))

    def test_ranks_of_a_node_with_two_gpus_see_both(self):
        r = bare_runner(gpus=2)
        self.assertEqual(r.launch("P", "node2", []), ["mpirun", "--oversubscribe", "-np", "2", "-x",
                                                      "CUDA_VISIBLE_DEVICES=0,1", "P"])
        self.assertFalse(r.lacks_gpus("node2"))
        self.assertTrue(bare_runner(gpus=1, mock=False).lacks_gpus("node2"))
        self.assertFalse(bare_runner(gpus=1, mock=False).lacks_gpus("gpu2"))  # whose ranks can share a GPU
        self.assertFalse(bare_runner(gpus=1, mock=True).lacks_gpus("node2"))

    def test_mpich_and_a_wrapper(self):
        r = bare_runner(impl="mpich")
        self.assertEqual(r.set_env("A", "1"), ["-env", "A", "1"])
        self.assertEqual(r.launch("P", "hetero", ["d"], wrap=["cs", "--tool"]),
                         ["mpirun", "-np", "1", "-env", "CUDA_VISIBLE_DEVICES", "0", "cs", "--tool", "P", "d", ":",
                          "-np", "2", "-env", "CUDA_VISIBLE_DEVICES", "", "cs", "--tool", "P", "d"])

    def test_gpu_count_under_the_mock(self):
        self.assertEqual(bare_runner(mock=True).count_gpus(), 1)


class Environment(unittest.TestCase):
    """What the builds and runs of the checks get in their environment."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        clean = {k: v for k, v in os.environ.items() if not k.startswith("DHIR_")}
        patch = mock.patch.dict(os.environ, clean, clear=True)
        patch.start()
        self.addCleanup(patch.stop)
        self.calls = []

        def run(cmd, log, timeout, env=None):
            self.calls.append((cmd, env))
            return 0, "PASS\n"

        patch = mock.patch.object(gpu_checks, "run", run)
        patch.start()
        self.addCleanup(patch.stop)
        self.runner = bare_runner(mock=False, build_timeout=1, run_timeout=1, sanitizer_timeout=1)
        r = self.runner
        r.root = r.results = r.progs = r.handwritten = pathlib.Path(self.tmp.name)
        r.build_script, r.checks, r.sanitizer = pathlib.Path("build.sh"), [], "cs"
        r.config_paths = {name: pathlib.Path(file) for name, (file, _, _) in gpu_checks.CONFIGS.items()}

    def test_small_kernels_are_split(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.runner.kernel("b/k", "k", "gpu2")
            self.runner.kernel("a/k.fatbin", "k", "gpu1", "--gpu-binary-format=fatbin")
        build, program, fatbin_build, _ = [env for _, env in self.calls]
        for env in (build, fatbin_build):
            self.assertEqual((env["DHIR_TASK_PARALLEL_MIN_WORK"], env["DHIR_DISTRIBUTE_MIN_WORK"]), ("0", "0"))
        self.assertNotIn("DHIR_PIPELINE", build)
        # A DHIR_PIPELINE is taken as it is, so it has to have the flags itself.
        self.assertTrue(fatbin_build["DHIR_PIPELINE"].endswith(
            " --task-parallel-min-work=0 --distribute-min-work=0 --gpu-binary-format=fatbin"))
        self.assertEqual(program["DHIR_GPU_RESIDENCY"], "all")

    def test_models_are_split_as_by_default(self):
        self.runner.build(self.runner.new_check("d/m"), "m.mlir", "m.c", "gpu2")
        self.assertNotIn("DHIR_DISTRIBUTE_MIN_WORK", self.calls[0][1])

    def test_sanitizer_runs_what_failed(self):
        self.runner.sanitize(self.runner.new_check("g/m"), "P", "gpu1", [], {"DHIR_GPU_RESIDENCY": "weights"})
        self.assertEqual(self.calls[0][1]["DHIR_GPU_RESIDENCY"], "weights")

    def test_a_chosen_residency_is_kept(self):
        self.runner.keep_on_gpu = "none"
        self.runner.run_prog(self.runner.new_check("a/k"), "P", "gpu1")
        self.assertEqual(self.calls[0][1]["DHIR_GPU_RESIDENCY"], "none")

    def test_ranks_share_the_cores(self):
        with mock.patch.object(os, "cpu_count", return_value=4), mock.patch.dict(os.environ):
            os.environ.pop("OMP_NUM_THREADS", None)
            for cfg, threads in (("gpu1", "4"), ("gpu2", "2"), ("node2", "2"), ("cpu3", "1")):
                self.assertEqual(self.runner.program_env(cfg)["OMP_NUM_THREADS"], threads)
            with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "3"}):
                self.assertEqual(self.runner.program_env("gpu2")["OMP_NUM_THREADS"], "3")

    def run_node2(self, peak, samples):
        class Watch(gpu_checks.GpuMemoryWatch):
            def __init__(self, enabled):
                super().__init__(False)
                self.peak, self.samples = peak, samples

        check = self.runner.new_check("g/m.node2")
        with mock.patch.object(gpu_checks, "GpuMemoryWatch", Watch):
            self.runner.run_prog(check, "P", "node2")
        return check

    def test_a_gpu_that_no_rank_uses(self):
        self.assertEqual(self.run_node2([900, 880], 20).status, "PASS")
        check = self.run_node2([1800, 3], 20)
        self.assertEqual((check.status, check.step), ("FAIL", "a GPU per rank"))
        self.assertIn("[1800, 3]", check.tail)
        # Too short to tell, which the report says.
        self.assertEqual(self.run_node2([900, 880], 20).note, "")
        check = self.run_node2([0, 0], 1)
        self.assertEqual((check.status, check.note),
                         ("PASS", "not checked that each rank used its own GPU: nvidia-smi answered 1 times"))

    def test_the_watch_keeps_each_gpus_peak(self):
        answers = iter(["5\n700\n", "300\n20\n"])
        with gpu_checks.GpuMemoryWatch(False) as watch:
            def command_output(cmd):
                answer = next(answers)
                if answer.startswith("300"):
                    watch.stop.set()
                return answer

            with mock.patch.object(gpu_checks, "command_output", command_output), \
                    mock.patch.object(watch.stop, "wait"):
                watch.watch()
        self.assertEqual((watch.peak, watch.samples), ([300, 700], 2))


class Residency(unittest.TestCase):
    """Check (g), with builds and runs that only say what they were asked."""

    def run_check(self, baseline, fail_in=None, cfg="gpu1", gpus=1, variants=None):
        r = bare_runner(mock=False, iters=5, rounds=2, gpus=gpus)
        r.baseline, r.checks, r.timings, r.profiles = baseline, [], [], []
        r.results = r.models = pathlib.Path("/nowhere")
        r.repo = REPO
        runs = []

        def run_prog(check, prog, cfg, args, extra_env):
            runs.append((prog, (extra_env or {}).get("DHIR_GPU_RESIDENCY")))
            check.status = "FAIL" if fail_in == len(runs) else "PASS"
            return f"DHIR_BENCH_MAX,iters=20,first_ms=9.0,mean_ms={len(runs)}.5,min_ms=1.0,max_ms=8.0\n"

        r.model_driver = lambda check, model, iters: f"driver{iters}"
        r.build = lambda check, mlir, driver, cfg, checkout=None: f"{driver}.{'old' if checkout else 'new'}"
        r.run_prog = run_prog
        with contextlib.redirect_stdout(io.StringIO()):
            r.residency("mlp", cfg, variants)
        return r, runs

    def test_variants_take_turns(self):
        r, runs = self.run_check("/old")
        turn = [("driver20.old", None), ("driver20.new", "none"), ("driver20.new", "weights"), ("driver20.new", "all")]
        self.assertEqual(runs, 2 * turn)
        name, times = r.timings[0]
        self.assertEqual(name, "g/mlp.gpu1")
        self.assertEqual(times["baseline"], [[9.0, 1.5, 1.0], [9.0, 5.5, 1.0]])
        self.assertEqual(times["all"], [[9.0, 4.5, 1.0], [9.0, 8.5, 1.0]])

    def test_without_a_baseline(self):
        r, runs = self.run_check(None)
        self.assertEqual([mode for _, mode in runs], 2 * ["none", "weights", "all"])
        self.assertNotIn("baseline", r.timings[0][1])

    def test_a_node_with_two_gpus_has_no_baseline(self):
        r, runs = self.run_check("/old", cfg="node2", gpus=2, variants=["baseline", "all"])
        self.assertEqual(runs, 2 * [("driver20.new", "all")])
        self.assertEqual(list(r.timings[0][1]), ["all"])
        r, runs = self.run_check("/old", cfg="node2", gpus=1)
        self.assertEqual((r.checks[0].status, r.checks[0].note, runs), ("SKIP", "needs 2 GPUs, nvidia-smi lists 1", []))

    def test_a_failing_run_ends_the_check(self):
        r, runs = self.run_check("/old", fail_in=2)
        self.assertEqual(len(runs), 2)
        self.assertEqual((r.checks[0].status, r.checks[0].note), ("FAIL", "in none"))
        self.assertEqual(r.timings, [])


class RunnerSetUp(unittest.TestCase):
    """The constructor, with mpirun's MPMD probe replaced."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        patches = [mock.patch.object(gpu_checks.Runner, "can_launch_mpmd", return_value=False),
                   mock.patch.dict(os.environ, {"DHIR_MPI_IMPL": "mpich"})]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def runner(self, **kwargs):
        return gpu_checks.Runner(options(root=self.root, **kwargs))

    def test_paths_and_mpi(self):
        r = self.runner()
        self.assertEqual((r.results, r.progs), (self.root / "results", self.root / "results" / "progs"))
        self.assertTrue(r.progs.is_dir())
        self.assertTrue((r.results / gpu_checks.RESULTS_MARKER).is_file())
        self.assertEqual(os.environ["DHIR_TEST_OUTPUT"], str(r.results))
        self.assertEqual((r.mpi_impl, r.mpi_flags, r.mpmd, r.gpus), ("mpich", [], False, 1))
        self.assertEqual(r.config_paths["gpu2"], REPO / "tests" / "configs" / "system_config_2_gpu.json")
        self.assertFalse(r.retargeted)

    def test_gpu_configs_retargeted(self):
        r = self.runner(gpu_arch="sm_75")
        self.assertTrue(r.retargeted)
        for name, (file, _, kind) in gpu_checks.CONFIGS.items():
            with self.subTest(name=name):
                if kind == "cpu":
                    self.assertEqual(r.config_paths[name], REPO / "tests" / "configs" / file)
                    continue
                self.assertEqual(r.config_paths[name], r.results / "configs_sm_75" / file)
                cfg = gpu_checks.json.loads(r.config_paths[name].read_text())
                archs = {gpu["arch"] for node in cfg["nodes"].values() for gpu in node.get("gpus", [])}
                self.assertEqual(archs, {"sm_75"})

    def test_configs_of_that_architecture_are_kept(self):
        r = self.runner(gpu_arch="sm_61")  # the GPU configs' own
        self.assertFalse(r.retargeted)
        self.assertFalse((r.results / "configs_sm_61").exists())

    def test_results_of_an_earlier_run_are_emptied(self):
        self.runner()
        (self.root / "results" / "old.log").write_text("old\n")
        self.runner()
        self.assertEqual(sorted(p.name for p in (self.root / "results").iterdir()),
                         [gpu_checks.RESULTS_MARKER, "progs"])

    def test_foreign_results_are_kept(self):
        (self.root / "results").mkdir()
        (self.root / "results" / "precious.txt").write_text("x\n")
        with self.assertRaises(SystemExit) as e:
            self.runner()
        self.assertIn("was not made by this script; not deleting it", str(e.exception.code))
        self.assertTrue((self.root / "results" / "precious.txt").exists())

    def test_setup_directory_results_are_emptied(self):
        (self.root / "colab_env.sh").write_text("")
        (self.root / "results").mkdir()
        (self.root / "results" / "old.log").write_text("x\n")
        self.runner()
        self.assertFalse((self.root / "results" / "old.log").exists())


class MockProblems(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = pathlib.Path(self.tmp.name) / "c.mock"

    def tearDown(self):
        self.tmp.cleanup()

    def rank_log(self, rank, *lines):
        pathlib.Path(f"{self.log}.{rank}").write_text("\n".join(lines) + "\n")

    def test_clean_logs(self):
        self.rank_log(0, "alloc d1 bytes=4", "free d1", "summary allocs=1 frees=1 live=0 launches=1")
        # Rank 1 and 2 have no log: CPU ranks never call into the GPU runtime.
        self.assertEqual(gpu_checks.Runner.mock_problems(self.log, 3), [])

    def test_a_gpu_rank_without_kernels(self):
        self.rank_log(0, "summary allocs=1 frees=1 live=0 launches=10")
        self.rank_log(1, "summary allocs=0 frees=0 live=0 launches=0")
        self.assertEqual(gpu_checks.Runner.mock_problems(self.log, 3, 1), [])
        self.assertEqual(gpu_checks.Runner.mock_problems(self.log, 3, 3),
                         ["rank 1: launched no kernel", "rank 2: launched no kernel"])

    def test_ranks_on_one_gpu(self):
        summary = "summary allocs=1 frees=1 live=0 launches=1"
        self.rank_log(0, "launch k smem=0", summary)
        self.rank_log(1, "launch k smem=0 device=1", summary + " device=1")
        self.assertEqual(gpu_checks.Runner.mock_problems(self.log, 2, 2, own_gpus=True), [])
        self.rank_log(1, "launch k smem=0", summary)
        self.assertEqual(gpu_checks.Runner.mock_problems(self.log, 2, 2), [])
        self.assertEqual(gpu_checks.Runner.mock_problems(self.log, 2, 2, own_gpus=True),
                         ["rank 1: launched kernels on GPU 0"])

    def test_problems(self):
        self.rank_log(0, "alloc d1 bytes=4", "error: host read of device memory d1", "summary allocs=1 live=0")
        self.rank_log(1, "alloc d1 bytes=4", "leak d1 bytes=4", "summary allocs=1 frees=0 live=1")
        self.rank_log(2, "alloc d1 bytes=4")
        self.assertEqual(gpu_checks.Runner.mock_problems(self.log, 3), [
            "rank 0: error: host read of device memory d1",
            "rank 1: leak d1 bytes=4",
            "rank 1: summary allocs=1 frees=0 live=1",
            "rank 2: no summary line: the program did not exit normally",
        ])


class Tail(unittest.TestCase):
    def test_runs_of_ir_are_cut(self):
        text = "\n".join(["a", *["  %0 = arith.addf"] * 6, "b", *["llvm.func"] * 3, "c"])
        self.assertEqual(gpu_checks.tail(text).splitlines(), [
            "a", "  %0 = arith.addf", "  %0 = arith.addf", "    [... 4 more lines of IR]", "b",
            "llvm.func", "llvm.func", "llvm.func", "c"])

    def test_last_lines(self):
        self.assertEqual(gpu_checks.tail("\n".join(map(str, range(100))), 3), "97\n98\n99")
        self.assertEqual(gpu_checks.tail("x\n\n"), "x")


class Report(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        self.runner = bare_runner(mock=True, gpu_arch=None)
        self.runner.root, self.runner.repo, self.runner.retargeted = self.root, REPO, False
        self.runner.results = self.root / "results"
        self.runner.progs = self.runner.results / "progs"
        self.runner.progs.mkdir(parents=True)
        (self.runner.results / gpu_checks.RESULTS_MARKER).write_text("")
        (self.runner.progs / "a_x").write_text("program")
        self.runner.checks, self.runner.profiles, self.runner.timings = [], [], []
        self.runner.baseline = None

    def tearDown(self):
        self.tmp.cleanup()

    def check(self, name, status, diff="-", tail="", note="", sanitizer=""):
        c = self.runner.new_check(name)
        c.status, c.diff, c.step, c.cmd, c.tail, c.note, c.sanitizer = status, diff, "run", "mpirun x", tail, note, \
            sanitizer
        c.log.write_text(f"log of {name}\n")
        return c

    def test_timings(self):
        self.runner.timings.append(("g/mlp.gpu1", {"none": [[9.0, 3.0, 2.0], [7.0, 1.0, 1.0], [8.0, 2.0, 0.5]]}))
        lines = self.runner.report().splitlines()
        self.assertEqual(lines[-3:], ["| Run | Variant | Runs | Per call | Best call | First call |",
                                      "|---|---|---|---|---|---|",
                                      "| mlp.gpu1 | none | 3 | 2.000 (1.000-3.000) | 0.500 | 8.0 |"])

    def test_the_baseline_has_its_own_commit(self):
        self.runner.baseline = self.root / "baseline"
        self.runner.baseline.mkdir()
        (self.runner.baseline / "built").write_text("0123abc\n")
        self.assertEqual(self.runner.baseline_name(), "0123abc")
        self.runner.args.baseline = self.runner.baseline = pathlib.Path("/elsewhere")
        self.assertEqual(self.runner.baseline_name(), "/elsewhere")

    def test_report_and_zip(self):
        self.check("a/x", "PASS", "0")
        self.check("a/y", "FAIL", tail=f"error at {self.root}/results/progs/a_y", sanitizer="ERROR SUMMARY: 1")
        self.check("a/z", "FAIL", tail=f"error at {self.root}/results/progs/a_z")
        self.check("d/mlp.gpu1", "SKIP", note="no models")
        self.runner.profiles.append(("d/mlp.cpu1", "DHIR_BENCH_MAX,mean_ms=1\n| 0 | node0 |\nGPU memcpy: n/a\n"))
        text = self.runner.report()
        self.assertEqual(text, (self.root / "gpu_report.txt").read_text())
        lines = text.splitlines()
        self.assertIn("(MOCK GPU RUNTIME: kernels did not run)", lines[0])
        body = lines[lines.index("checks: 1 PASS, 2 FAIL, 1 SKIP"):]
        self.assertEqual(body[:6], ["checks: 1 PASS, 2 FAIL, 1 SKIP", "", "PASS a/x 0", "FAIL a/y -", "FAIL a/z -",
                                    "SKIP d/mlp.gpu1 -  (no models)"])
        self.assertIn("--- FAIL a/y: step run", body)
        self.assertIn("error at $DHIR_COLAB/results/progs/a_y", body)
        self.assertEqual(body[body.index("--- FAIL a/z: step run") + 2], "(same output as a/y)")
        self.assertEqual(body[body.index("sanitizer:") + 1], "ERROR SUMMARY: 1")
        self.assertEqual(body[-4:], ["=== profiles (f): per rank, the timed calls after the first; times in ms",
                                     "-- d/mlp.cpu1: DHIR_BENCH_MAX,mean_ms=1", "GPU memcpy: n/a", "| 0 | node0 |"])
        self.assertNotIn(str(self.root), text)
        with zipfile.ZipFile(self.root / "gpu_logs.zip") as z:
            self.assertEqual(sorted(z.namelist()), ["gpu_report.txt", "results/a_x.log", "results/a_y.log",
                                                    "results/a_z.log", "results/d_mlp.gpu1.log"])

    def test_long_reports_are_cut(self):
        for i in range(gpu_checks.REPORT_LIMIT + 10):
            self.check(f"a/k{i}", "PASS")
        lines = self.runner.report().splitlines()
        self.assertEqual(len(lines), gpu_checks.REPORT_LIMIT + 1)
        self.assertEqual(lines[-1], f"[report cut at {gpu_checks.REPORT_LIMIT} lines; the rest is in the logs zip]")


if __name__ == "__main__":
    unittest.main()
