#!/usr/bin/env python3
"""The GPU checks of the Colab kit; run_gpu_checks.sh sets up the environment and runs this.

  gpu_checks.py --root DIR [--repo CHECKOUT] [--only REGEX] [--iters N] [--rounds N] [--baseline CHECKOUT] [--mock]
                [--gpu-arch sm_NN]

DIR is setup.sh's directory (DIR/models: the exported models), or any directory for the kit's files. CHECKOUT (source
and build) defaults to the checkout this script is in (setup.sh's DIR/avial). Each program is built
once (tests/tools/build_and_run_mpi.sh --build-only) and run with mpirun directly, so that the heterogeneous checks
can use the MPMD launch a real cluster would (Open MPI's syntax; with MPICH, -env CUDA_VISIBLE_DEVICES 0 etc.):
  mpirun -np 1 -x CUDA_VISIBLE_DEVICES=0 prog : -np 2 -x CUDA_VISIBLE_DEVICES= prog
If mpirun cannot launch MPMD at all (Ubuntu 26.04's Open MPI 5.0.10 segfaults on any `:` launch, in PMIx; its MPICH
works), the heterogeneous checks fail and say so.

Checks:
  a/<kernel>       small kernels on a 1-GPU-node config (1 rank), checked against the driver's C reference. For a, b,
                   c and h, every op that can be is split over the nodes, as in lit: by default, ops this small all
                   run on the first node
                   a/matmul_odd.fatbin also embeds a fatbin (ptxas) instead of PTX
  b/<kernel>       the same on a 2-GPU-node config: on a host with two GPUs (Kaggle) a rank on each, else
                   both ranks sharing GPU 0
  c/<kernel>       heterogeneous: 1 GPU rank + 2 CPU ranks (MPMD)
  h/<kernel>       the same on one node with two GPUs: both ranks see both, and the runtime gives each its own. Like the
                   other checks on that config (node2), skipped on a host with fewer GPUs
  d/<model>.<cfg>  mlp, resnet18, transformer_block against the PyTorch goldens, on gpu1, gpu2, node2, hetero, and on
                   CPU-only configs of 1 and 3 ranks for comparison. Also checks mlp_wide when exported.
                   dhir-opt decides here what to split.
  e/sanitizer      compute-sanitizer memcheck on a/matmul_odd
  g/<model>.<cfg>  the time per call with less or more kept on the GPU between tasks (DHIR_GPU_RESIDENCY=none, weights,
                   all), and with the programs of an older commit (DIR/baseline, from make_bundle.sh --baseline);
                   without the profiler, which waits for every copy, and in turns, so that a change of the host's
                   speed meets all of them. Also for a larger model, resnet18_224_b32 (32 images of 224x224), with
                   all: whether two GPUs are faster than one
  f                the d runs are built with the profiler and run in bench mode (first call checked, then
                   --iters timed calls): their profiler tables close the report
Data stays on the GPU between tasks (DHIR_GPU_RESIDENCY=all) in all checks but g, as this tests the most of
libdhir_gpu; programs keep nothing there by default. A DHIR_GPU_RESIDENCY in the environment is used instead.
A failing GPU run is run again under compute-sanitizer for the report.

Writes DIR/gpu_report.txt (short enough to paste), DIR/results/<check>.log, and DIR/gpu_logs.zip. DIR/results is
emptied first, but only if this script made it (it leaves a marker file there) or DIR is setup.sh's.
--mock (for testing the kit and the GPU path without a GPU, as CI does) links the mock GPU runtime instead: kernels
do not run, so results are not checked and there is no sanitizer, but a run fails if the host touches device memory,
a GPU call is wrong, a device buffer is never freed, two ranks of a node use the same GPU, or, in checks a, b, c and h,
a GPU rank launches no kernel.
"""
import argparse
import datetime
import json
import os
import pathlib
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import zipfile

KERNELS = ["matmul_odd", "conv2d", "pool2d", "matmul_relu", "gpu_reuse", "argmax_rows", "math_exp", "math_erf",
           "gpu_residency", "copy_rows"]
MODELS = ["mlp", "resnet18", "transformer_block"]
LARGE_MODEL = "resnet18_224_b32"
# name: (config file, ranks, kind)
CONFIGS = {
    "gpu1": ("system_config_1_gpu.json", 1, "gpu"),
    "gpu2": ("system_config_2_gpu.json", 2, "gpu"),
    "node2": ("system_config_1_node_2_gpus.json", 2, "node"),
    "hetero": ("system_config_3_hetero.json", 3, "hetero"),
    "cpu1": ("system_config_1_cpu.json", 1, "cpu"),
    "cpu3": ("system_config_3_cpu.json", 3, "cpu"),
}
# What check (g) compares: the name in the report, and DHIR_GPU_RESIDENCY (None: the baseline's programs, with the
# setting of the other checks if they know it).
VARIANTS = [("baseline", None), ("none", "none"), ("weights", "weights"), ("all", "all")]
# The least memory, in MiB, that a GPU has in use while a program runs on it: its CUDA context alone takes more.
GPU_IN_USE_MIB = 60
# With fewer answers from nvidia-smi during a run, all of them may have come before the ranks used their GPUs.
MIN_SAMPLES = 8
TAIL = 60
REPORT_LIMIT = 360
# dhir-opt's flags for the small kernels, and the variables build_and_run_mpi.sh takes them from: give every loop nest
# its threads and split every op over the nodes (tests/linalg/handwritten/lit.local.cfg).
KERNEL_FLAGS = "--task-parallel-min-work=0 --distribute-min-work=0"
KERNEL_ENV = {"DHIR_TASK_PARALLEL_MIN_WORK": "0", "DHIR_DISTRIBUTE_MIN_WORK": "0"}
# Left in DIR/results, so that a later run knows it may delete the directory.
RESULTS_MARKER = ".made-by-gpu-checks"


class Check:
    def __init__(self, name):
        self.name, self.status, self.diff, self.step, self.cmd = name, "SKIP", "-", "", ""
        self.tail, self.sanitizer, self.seconds, self.note, self.log = "", "", 0.0, "", ""


def run(cmd, log, timeout, env=None):
    """Runs cmd with its output appended to log; returns (exit code or None on timeout, output). The output goes to
    a temporary file, not a pipe: on a timeout the process group is killed, and a descendant that left it (setsid)
    cannot keep this function waiting, as it could on a pipe."""
    start = time.monotonic()
    with tempfile.TemporaryFile() as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        try:
            rc = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
            rc = None
        f.seek(0)
        out = f.read().decode("utf-8", errors="replace")
    if rc is None:
        out += f"\n[timed out after {timeout}s]\n"
    with open(log, "a") as f:
        f.write(f"$ {' '.join(map(str, cmd))}\n{out}\n[exit {rc}, {time.monotonic() - start:.1f}s]\n\n")
    return rc, out


IR_LINE = re.compile(r'^\s*(["%^}]|\(|llvm\.|gpu\.|func\.|memref\.|arith\.|scf\.|module|builtin)')


def tail(text, n=TAIL):
    """The last n lines of text, with every run of more than 4 lines of MLIR (diagnostics print the op) cut to
    its first 2."""
    out, run_ = [], []

    def flush():
        if len(run_) > 4:
            out.extend(run_[:2] + [f"    [... {len(run_) - 2} more lines of IR]"])
        else:
            out.extend(run_)
        run_.clear()

    for line in text.rstrip().splitlines():
        if IR_LINE.match(line):
            run_.append(line)
        else:
            flush()
            out.append(line)
    flush()
    return "\n".join(out[-n:])


def command_output(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


class GpuMemoryWatch:
    """While entered, asks nvidia-smi about every half second how much memory each GPU has in use; `peak` has the most
    seen, in MiB, by GPU, and nothing if not `enabled`; `samples` counts the answers."""

    def __init__(self, enabled):
        self.peak, self.samples, self.stop = [], 0, threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True) if enabled else None

    def watch(self):
        while not self.stop.is_set():
            used = command_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).split()
            if used and all(u.isdigit() for u in used):
                self.samples += 1
                self.peak = [max(pair) for pair in zip(map(int, used), self.peak or [0] * len(used))]
            self.stop.wait(0.5)

    def __enter__(self):
        if self.thread:
            self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        if self.thread:
            self.thread.join()


class Runner:
    def __init__(self, args):
        self.args = args
        self.root = args.root.resolve()
        self.repo = args.repo.resolve()
        self.models = self.root / "models"
        self.results = self.root / "results"
        self.progs = self.results / "progs"
        self.prepare_results()
        self.build_script = self.repo / "tests" / "tools" / "build_and_run_mpi.sh"
        self.handwritten = self.repo / "tests" / "linalg" / "handwritten"
        self.configs = self.repo / "tests" / "configs"
        self.mpirun = shutil.which("mpirun") or "mpirun"
        self.mpi_impl = os.environ.get("DHIR_MPI_IMPL") or command_output(
            ["bash", str(self.repo / "tests" / "tools" / "mpi_impl.sh")]) or "openmpi"
        # Open MPI refuses more ranks than cores without --oversubscribe; MPICH's Hydra allows them.
        self.mpi_flags = ["--oversubscribe"] if self.mpi_impl == "openmpi" else []
        self.mpmd = self.can_launch_mpmd()
        self.gpus = self.count_gpus()
        self.sanitizer = shutil.which("compute-sanitizer")
        self.checks, self.profiles = [], []
        self.baseline = args.baseline.resolve() if args.baseline else self.root / "baseline"
        self.keep_on_gpu = os.environ.get("DHIR_GPU_RESIDENCY") or "all"
        if not (self.baseline / "build" / "bin" / "dhir-opt").is_file():
            if args.baseline:
                sys.exit(f"gpu_checks.py: no build in {self.baseline}")
            self.baseline = None
        self.timings = []  # Check (g)'s rows
        # Kept work dirs of failed builds land here, so they go into the zip.
        os.environ["DHIR_TEST_OUTPUT"] = str(self.results)
        self.config_paths = {name: self.configs / file for name, (file, _, _) in CONFIGS.items()}
        self.retargeted = False
        if args.gpu_arch:
            # The GPU configs with every GPU's architecture replaced, where it differs.
            arch_dir = self.results / f"configs_{args.gpu_arch}"
            for name, (file, _, _) in CONFIGS.items():
                cfg = json.loads((self.configs / file).read_text())
                gpus = [gpu for node in cfg["nodes"].values() for gpu in node.get("gpus", [])]
                if all(gpu["arch"] == args.gpu_arch for gpu in gpus):
                    continue
                for gpu in gpus:
                    gpu["arch"] = args.gpu_arch
                arch_dir.mkdir(exist_ok=True)
                self.config_paths[name] = arch_dir / file
                self.config_paths[name].write_text(json.dumps(cfg, indent=2))
                self.retargeted = True

    def prepare_results(self):
        """Empties DIR/results, if this script made it or DIR is setup.sh's, and leaves the marker in it."""
        if not (self.repo / "tests" / "tools" / "build_and_run_mpi.sh").is_file():
            sys.exit(f"gpu_checks.py: {self.repo} is not a DHIR checkout (pass --repo)")
        if self.results.exists():
            if not (self.results / RESULTS_MARKER).exists() and not (self.root / "colab_env.sh").exists():
                sys.exit(f"gpu_checks.py: {self.results} was not made by this script; not deleting it "
                         "(pass another --root)")
            shutil.rmtree(self.results)
        self.progs.mkdir(parents=True)
        (self.results / RESULTS_MARKER).write_text("made by tools/colab/gpu_checks.py, which empties this directory\n")

    def selected(self, name):
        return not self.args.only or self.args.only.search(name)

    def env(self, **extra):
        env = dict(os.environ)
        env.update(extra)
        return env

    def program_env(self, cfg, extra_env=None):
        """The environment of a program's run for config cfg: its ranks share the host's cores."""
        threads = os.environ.get("OMP_NUM_THREADS") or str(max(1, (os.cpu_count() or 1) // CONFIGS[cfg][1]))
        env = self.env(**{"DHIR_GPU_RESIDENCY": self.keep_on_gpu, "OMP_NUM_THREADS": threads, **(extra_env or {})})
        # --build-only stops before build_and_run_mpi.sh sets ASan's program options.
        # Keep the compiler's options intact and enable poisoning only for mock GPU runs.
        if self.args.mock and CONFIGS[cfg][2] != "cpu" and env.get("DHIR_MOCK_GPU_ASAN") == "1":
            options = env.get("ASAN_OPTIONS", "")
            env["ASAN_OPTIONS"] = (options + ":" if options else "") + "detect_leaks=0:allow_user_poisoning=1"
            env["OMPI_MCA_memory"] = "^patcher"
        return env

    # --- building and launching ------------------------------------------------------------

    def build(self, check, mlir, driver, cfg, profile=False, small=False, pipeline_extra="", checkout=None):
        """Builds a program for config cfg, with the compiler and runtimes of `checkout` (default: this one's); returns
        its path, or None (check updated) on failure. `small`: split its ops over threads and nodes however small."""
        _, ranks, kind = CONFIGS[cfg]
        prog = self.progs / (check.name.replace("/", "_") + (".baseline" if checkout else ""))
        script = checkout / "tests" / "tools" / "build_and_run_mpi.sh" if checkout else self.build_script
        cmd = ["bash", str(script), str(mlir), "--driver", str(driver), "--np", str(ranks),
               "--config", str(self.config_paths[cfg]), "--build-only", str(prog)]
        if kind != "cpu":
            cmd.append("--mock-gpu" if self.args.mock else "--gpu")
        if profile:
            cmd.append("--profile")
        env = self.env(**(KERNEL_ENV if small else {}))
        if checkout:
            env["DHIR_BUILD_DIR"] = str(checkout / "build")
        if pipeline_extra:
            env["DHIR_PIPELINE"] = (f"--mpi-impl={self.mpi_impl} --linalg-to-dhir --std-to-dhir --dhir-to-mpi "
                                    f"--lower-to-llvm {KERNEL_FLAGS + ' ' if small else ''}{pipeline_extra}")
        rc, out = run(cmd, check.log, self.args.build_timeout, env)
        if rc != 0:
            check.status, check.step, check.cmd = "FAIL", "compile", " ".join(cmd)
            check.tail = tail(out)
            return None
        return prog

    def can_launch_mpmd(self):
        """Whether mpirun runs a two-app-context (MPMD) launch."""
        try:
            return subprocess.run([self.mpirun, *self.mpi_flags, "-np", "1", "true", ":", "-np", "1", "true"],
                                  capture_output=True, timeout=120).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False

    def set_env(self, name, value):
        """mpirun's arguments that set an environment variable for the app context they precede."""
        return ["-x", f"{name}={value}"] if self.mpi_impl == "openmpi" else ["-env", name, value]

    def count_gpus(self):
        """The GPUs on this host, as nvidia-smi lists them (it ignores CUDA_VISIBLE_DEVICES); 1 under the mock, which
        has as many as a config needs."""
        if self.args.mock:
            return 1
        return len(command_output(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"]).splitlines())

    def own_gpus(self, ranks):
        """Whether the ranks of a GPU config each get a GPU of their own (else they share GPU 0)."""
        return 1 < ranks <= self.gpus and self.mpmd

    def lacks_gpus(self, cfg):
        """Whether config cfg needs more GPUs on one node than this host has."""
        _, ranks, kind = CONFIGS[cfg]
        return kind == "node" and not self.args.mock and self.gpus < ranks

    def skip_without_gpus(self, check, cfg):
        """Whether check needs more GPUs than there are; if so, notes that."""
        if self.lacks_gpus(cfg):
            check.note = f"needs {CONFIGS[cfg][1]} GPUs, nvidia-smi lists {self.gpus}"
            print(f"SKIP {check.name} ({check.note})", flush=True)
            return True
        return False

    def launch(self, prog, cfg, args, wrap=()):
        """The mpirun command line for config cfg; `wrap` (e.g. compute-sanitizer) goes before the program."""
        _, ranks, kind = CONFIGS[cfg]
        exe = [*wrap, str(prog), *args]
        if kind == "gpu":
            # Every GPU node of these configs has one GPU, and the runtime matches a rank to a node by the number of
            # GPUs it sees: each rank must see exactly one, also on a host with several (Kaggle's two T4s).
            if self.own_gpus(ranks):
                cmd = [self.mpirun, *self.mpi_flags]
                for r in range(ranks):
                    cmd += [*([":"] if r else []), "-np", "1", *self.set_env("CUDA_VISIBLE_DEVICES", str(r)), *exe]
                return cmd
            return [self.mpirun, *self.mpi_flags, "-np", str(ranks), *self.set_env("CUDA_VISIBLE_DEVICES", "0"), *exe]
        if kind == "node":
            # Every rank sees all GPUs of the node.
            visible = ",".join(map(str, range(ranks)))
            return [self.mpirun, *self.mpi_flags, "-np", str(ranks), *self.set_env("CUDA_VISIBLE_DEVICES", visible),
                    *exe]
        if kind == "hetero":
            return [self.mpirun, *self.mpi_flags, "-np", "1", *self.set_env("CUDA_VISIBLE_DEVICES", "0"), *exe, ":",
                    "-np", str(ranks - 1), *self.set_env("CUDA_VISIBLE_DEVICES", ""), *exe]
        # A CPU-only config: hide the GPUs, so that ranks match its CPU nodes.
        return [self.mpirun, *self.mpi_flags, "-np", str(ranks), *self.set_env("CUDA_VISIBLE_DEVICES", ""), *exe]

    def run_prog(self, check, prog, cfg, args=(), extra_env=None, must_launch=False):
        """Runs a program and updates the check; returns its output. `must_launch`: under the mock, which does not check
        results, fail if a GPU rank launches no kernel."""
        env = self.program_env(cfg, extra_env)
        mock_log = None
        if self.args.mock and CONFIGS[cfg][2] != "cpu":
            env["DHIR_FAKE_GPU_COUNT"] = str(CONFIGS[cfg][1]) if CONFIGS[cfg][2] == "node" else "1"
            mock_log = check.log.with_suffix(".mock")
            env["DHIR_MOCK_GPU_LOG"] = str(mock_log)
        cmd = self.launch(prog, cfg, list(args))
        if CONFIGS[cfg][2] == "hetero" and not self.mpmd:
            check.status, check.step, check.cmd = "FAIL", "MPMD launch", " ".join(cmd)
            check.tail = (f"{self.mpirun} cannot launch MPMD (`mpirun -np 1 true : -np 1 true` fails), so the 1 GPU + "
                          "2 CPU launch cannot run. Ubuntu 26.04's Open MPI (5.0.10) has this bug; its MPICH works.")
            return ""
        with GpuMemoryWatch(CONFIGS[cfg][2] == "node" and not self.args.mock) as watch:
            rc, out = run(cmd, check.log, self.args.run_timeout, env)
        # The results are right even if all ranks use one GPU. A short run may end between two samples.
        if rc == 0 and watch.samples >= MIN_SAMPLES and min(watch.peak[:CONFIGS[cfg][1]]) < GPU_IN_USE_MIB:
            check.status, check.step, check.cmd = "FAIL", "a GPU per rank", " ".join(cmd)
            check.tail = f"the most memory in use on each GPU during the run, in MiB: {watch.peak}"
            return out
        if rc == 0 and CONFIGS[cfg][2] == "node" and not self.args.mock and watch.samples < MIN_SAMPLES:
            check.note = f"not checked that each rank used its own GPU: nvidia-smi answered {watch.samples} times"
        if mock_log and rc == 0:
            _, ranks, kind = CONFIGS[cfg]
            problems = self.mock_problems(mock_log, ranks, (1 if kind == "hetero" else ranks) if must_launch else 0,
                                          own_gpus=kind == "node")
            if problems:
                check.status, check.step, check.cmd = "FAIL", "mock GPU log", " ".join(cmd)
                check.tail = "\n".join(problems[:TAIL])
                return out
        diffs = re.findall(r"max abs diff (\S+)", out)
        if diffs:
            check.diff = " ".join(diffs)
        ok_line = "MOCK-GPU-DONE" if self.args.mock and CONFIGS[cfg][2] != "cpu" else "PASS"
        if rc == 0 and re.search(rf"^{ok_line}", out, re.M):
            check.status = "PASS"
        else:
            check.status, check.step, check.cmd = ("TIMEOUT" if rc is None else "FAIL"), "run", " ".join(cmd)
            check.tail = tail(out)
            if CONFIGS[cfg][2] != "cpu":
                check.sanitizer = self.sanitize(check, prog, cfg, args, extra_env)
        return out

    @staticmethod
    def mock_problems(log, ranks, launching=0, own_gpus=False):
        """What the mock GPU runtime's per-rank logs show wrong: errors, leaked device buffers, a GPU rank whose
        log has no summary (it did not exit normally), one of the first `launching` ranks that launched no kernel,
        and with `own_gpus`, a rank r that used another GPU than number r."""
        problems = []
        for r in range(ranks):
            path = log.parent / f"{log.name}.{r}"
            if not path.exists():  # a CPU rank never calls into the GPU runtime
                if r < launching:
                    problems.append(f"rank {r}: launched no kernel")
                continue
            lines = path.read_text(errors="replace").splitlines()
            problems += [f"rank {r}: {line}" for line in lines if line.startswith(("error", "leak"))]
            # The mock names the GPU at the end of each line, unless it is the first.
            used = {int(m.group(1)) if (m := re.search(r" device=(\d+)$", line)) else 0
                    for line in lines if line.startswith("launch")}
            if own_gpus and used - {r}:
                problems.append(f"rank {r}: launched kernels on GPU {min(used - {r})}")
            summary = [line for line in lines if line.startswith("summary")]
            if not summary:
                problems.append(f"rank {r}: no summary line: the program did not exit normally")
            elif not re.search(r"\blive=0\b", summary[-1]):
                problems.append(f"rank {r}: {summary[-1]}")
            elif r < launching and re.search(r"\blaunches=0\b", summary[-1]):
                problems.append(f"rank {r}: launched no kernel")
        return problems

    def sanitize(self, check, prog, cfg, args, extra_env=None):
        """compute-sanitizer's summary of the run, or why there is none."""
        if self.args.mock:
            return "(no sanitizer under the mock)"
        if not self.sanitizer:
            return "(no compute-sanitizer on PATH)"
        wrap = [self.sanitizer, "--tool", "memcheck", "--print-limit", "10", "--error-exitcode", "9"]
        rc, out = run(self.launch(prog, cfg, list(args), wrap), check.log, self.args.sanitizer_timeout,
                      self.program_env(cfg, extra_env))
        lines = [line for line in out.splitlines() if line.startswith("=========")]
        summary = [line for line in lines if "ERROR SUMMARY" in line]
        return "\n".join(lines[:16] + ([] if any(s in lines[:16] for s in summary) else summary)) or tail(out, 10)

    def new_check(self, name):
        check = Check(name)
        check.log = self.results / (name.replace("/", "_") + ".log")
        self.checks.append(check)
        return check

    # --- the checks ----------------------------------------------------------------------------

    def kernel(self, name, kernel, cfg, pipeline_extra="", driver_args=()):
        if not self.selected(name):
            return
        check = self.new_check(name)
        if self.skip_without_gpus(check, cfg):
            return
        start = time.monotonic()
        prog = self.build(check, self.handwritten / f"{kernel}.mlir", self.handwritten / f"{kernel}_driver.c", cfg,
                          small=True, pipeline_extra=pipeline_extra)
        if prog:
            self.run_prog(check, prog, cfg, driver_args, must_launch=True)
        check.seconds = time.monotonic() - start
        print(f"{check.status} {name} {check.diff} ({check.seconds:.0f}s)", flush=True)

    def sanitizer_check(self):
        name = "e/sanitizer.matmul_odd"
        if not self.selected(name):
            return
        check = self.new_check(name)
        if self.args.mock or not self.sanitizer:
            check.note = "mock" if self.args.mock else "no compute-sanitizer"
            print(f"SKIP {name} ({check.note})", flush=True)
            return
        prog = self.build(check, self.handwritten / "matmul_odd.mlir", self.handwritten / "matmul_odd_driver.c",
                          "gpu1", small=True)
        if prog:
            wrap = [self.sanitizer, "--tool", "memcheck", "--leak-check", "full", "--print-limit", "10",
                    "--error-exitcode", "9"]
            cmd = self.launch(prog, "gpu1", [], wrap)
            rc, out = run(cmd, check.log, self.args.sanitizer_timeout, self.program_env("gpu1"))
            summary = [line for line in out.splitlines() if "ERROR SUMMARY" in line or "LEAK SUMMARY" in line]
            check.diff = "; ".join(s.strip("= ") for s in summary) or "-"
            if rc == 0 and re.search(r"^PASS", out, re.M) and summary:
                check.status = "PASS"
            else:
                check.status, check.step, check.cmd = ("TIMEOUT" if rc is None else "FAIL"), "run", " ".join(cmd)
                check.tail = tail(out)
        print(f"{check.status} {name} {check.diff}", flush=True)

    def model_driver(self, check, model, iters):
        """The bench driver of a model for `iters` timed calls, or None (check updated)."""
        mdir = self.models / model
        if not (mdir / f"{model}.mlir").is_file():
            check.note = f"no {mdir}/{model}.mlir in the bundle"
            print(f"SKIP {check.name} ({check.note})", flush=True)
            return None
        driver = self.results / f"{model}_bench{iters}.c"
        if not driver.exists():
            meta = (mdir / f"{model}.json").read_text()
            function = re.search(r'"function"\s*:\s*"([^"]+)"', meta).group(1)
            rc, out = run([sys.executable, str(self.repo / "frontends" / "common" / "emit_driver.py"),
                           str(mdir / f"{model}.mlir"), "--function", function, "--bench", str(iters),
                           "--warmup", "1", "-o", str(driver)], check.log, 300)
            if rc != 0:
                check.status, check.step, check.tail = "FAIL", "emit_driver", tail(out)
                return None
        return driver

    def model(self, model, cfg):
        name = f"d/{model}.{cfg}"
        if not self.selected(name):
            return
        check = self.new_check(name)
        if self.skip_without_gpus(check, cfg):
            return
        start = time.monotonic()
        mdir = self.models / model
        driver = self.model_driver(check, model, self.args.iters)
        if not driver:
            return
        prog = self.build(check, mdir / f"{model}.mlir", driver, cfg, profile=True)
        if prog:
            out = self.run_prog(check, prog, cfg, [str(mdir / model)])
            if check.status == "PASS":
                self.profiles.append((name, out))
        check.seconds = time.monotonic() - start
        print(f"{check.status} {name} {check.diff} ({check.seconds:.0f}s)", flush=True)

    def residency(self, model, cfg, variants=None):
        """Times a model on config cfg, in the VARIANTS that `variants` names (default: all)."""
        name = f"g/{model}.{cfg}"
        if not self.selected(name):
            return
        check = self.new_check(name)
        if self.skip_without_gpus(check, cfg):
            return
        start = time.monotonic()
        mdir = self.models / model
        driver = self.model_driver(check, model, 2 if self.args.mock else 4 * self.args.iters)
        if not driver:
            return
        progs = {None: self.build(check, mdir / f"{model}.mlir", driver, cfg)}
        # An older commit may not know nodes with several GPUs.
        has_baseline = self.baseline and CONFIGS[cfg][2] != "node"
        if progs[None] and has_baseline:
            progs["baseline"] = self.build(check, mdir / f"{model}.mlir", driver, cfg, checkout=self.baseline)
        if not all(progs.values()):
            return
        times = {variant: [] for variant, _ in VARIANTS
                 if (variant != "baseline" or has_baseline) and (not variants or variant in variants)}
        for _ in range(1 if self.args.mock else self.args.rounds):
            for variant, mode in VARIANTS:
                if variant not in times:
                    continue
                out = self.run_prog(check, progs["baseline" if mode is None else None], cfg, [str(mdir / model)],
                                    {"DHIR_GPU_RESIDENCY": mode} if mode else None)
                bench = re.search(r"^DHIR_BENCH_MAX,.*first_ms=([0-9.]+),mean_ms=([0-9.]+),min_ms=([0-9.]+)", out, re.M)
                if check.status != "PASS" or not bench:
                    check.note = f"in {variant}"
                    if check.status == "PASS":
                        check.status, check.step, check.tail = "FAIL", "run", tail(out)
                    break
                times[variant].append([float(ms) for ms in bench.groups()])
            if check.status != "PASS":
                break
        else:
            self.timings.append((name, times))
        check.seconds = time.monotonic() - start
        print(f"{check.status} {name} {check.diff} ({check.seconds:.0f}s)", flush=True)

    def run_all(self):
        for k in KERNELS:
            self.kernel(f"a/{k}", k, "gpu1")
        self.kernel("a/matmul_odd.fatbin", "matmul_odd", "gpu1", "--gpu-binary-format=fatbin")
        self.sanitizer_check()
        for k in KERNELS:
            self.kernel(f"b/{k}", k, "gpu2")
        for k in KERNELS:
            self.kernel(f"c/{k}", k, "hetero")
        for k in KERNELS:
            self.kernel(f"h/{k}", k, "node2")
        # The split consumer reads both argmax outputs on every rank. The small-kernel
        # flags already force this split, including for two GPUs on the same node.
        for group, cfg in (("b", "gpu2"), ("c", "hetero"), ("h", "node2")):
            self.kernel(f"{group}/argmax_rows.broadcast", "argmax_rows", cfg, driver_args=("--check-peers",))
        models = list(MODELS)
        if (self.models / "mlp_wide" / "mlp_wide.mlir").is_file():
            models.append("mlp_wide")
        for m in models:
            for cfg in CONFIGS:
                self.model(m, cfg)
        for m in MODELS:
            for cfg in ("gpu1", "gpu2", "node2", "hetero"):
                self.residency(m, cfg)
        for cfg in ("gpu1", "gpu2", "node2"):
            self.residency(LARGE_MODEL, cfg, ["baseline", "all"])

    # --- the report ------------------------------------------------------------------------------

    def bundle_info(self):
        info = {}
        bundle_info = self.repo / "BUNDLE_INFO"
        if bundle_info.exists():
            for line in bundle_info.read_text().splitlines():
                k, _, v = line.partition("=")
                info[k] = v
        return info

    def header(self):
        info = self.bundle_info()
        gpu = "; ".join(command_output(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap",
                                        "--format=csv,noheader"]).splitlines()) or "none"
        placement = "a GPU per rank" if self.own_gpus(CONFIGS["gpu2"][1]) else "ranks share GPU 0"
        cuda = re.search(r"release ([0-9.]+)", command_output(["ptxas", "--version"]))
        llvm = command_output([os.environ.get("LLVM_CONFIG", "llvm-config"), "--version"])
        mpi = command_output([self.mpirun, "--version"]).splitlines()
        # MPICH's Hydra starts with "HYDRA build details:" and gives the version on a later line.
        mpi = [f"mpirun (MPICH {line.split(':', 1)[1].strip()})"
               for line in mpi if line.strip().startswith("Version:")] or mpi
        mpi_line = mpi[0] if mpi else (f"mpirun ({self.mpi_impl}; --version failed)" if shutil.which(self.mpirun)
                                       else "no mpirun")
        if not self.mpmd:
            mpi_line += " (CANNOT LAUNCH MPMD)"
        return [
            f"DHIR GPU report {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M} UTC"
            + ("  (MOCK GPU RUNTIME: kernels did not run)" if self.args.mock else "")
            + (f"  (GPU configs retargeted to {self.args.gpu_arch})" if self.retargeted else ""),
            f"bundle: {info.get('commit', '?')} on {info.get('branch', '?')} ({info.get('subject', '')})",
            f"GPU: {gpu}; CUDA toolkit {cuda.group(1) if cuda else '?'}; gpu2 config: {placement}",
            f"LLVM {llvm}; {mpi_line}; {os.cpu_count()} CPUs",
            f"DHIR_GPU_RESIDENCY={self.keep_on_gpu}, but in (g) as its table says",
        ]

    def baseline_name(self):
        """The commit of the baseline's programs, which setup.sh left in DIR/baseline/built, or the --baseline path."""
        built = self.root / "baseline" / "built"
        if self.args.baseline or not built.is_file():
            return str(self.baseline)
        return built.read_text().strip()

    def report(self):
        lines = self.header()
        counts = {s: sum(c.status == s for c in self.checks) for s in ("PASS", "FAIL", "TIMEOUT", "SKIP")}
        lines.append("checks: " + ", ".join(f"{n} {s}" for s, n in counts.items() if n))
        lines.append("")
        lines += [f"{c.status} {c.name} {c.diff}" + (f"  ({c.note})" if c.note else "") for c in self.checks]

        failures = [c for c in self.checks if c.status in ("FAIL", "TIMEOUT")]
        seen = {}
        for i, c in enumerate(failures):
            lines += ["", f"--- {c.status} {c.name}: step {c.step}", f"$ {c.cmd}"]
            # Work dirs and program names differ between otherwise equal failures.
            key = re.sub(r"\S*(work|progs)/\S*", "<path>", c.tail)
            if key in seen:
                lines.append(f"(same output as {seen[key]})")
            else:
                seen[key] = c.name
                lines.append(c.tail if i < 4 else tail(c.tail, 15))
            if c.sanitizer:
                lines += ["sanitizer:", c.sanitizer]

        if self.timings:
            lines += ["", "=== time per call (g), in ms, without the profiler: the median of the runs' means (and their "
                      "range); the best call; the first call"]
            if self.baseline:
                lines.append(f"baseline: the programs of {self.baseline_name()}")
            lines += ["| Run | Variant | Runs | Per call | Best call | First call |", "|---|---|---|---|---|---|"]
            for name, times in self.timings:
                for variant, runs in times.items():
                    first, mean, best = zip(*runs)
                    lines.append(f"| {name[2:]} | {variant} | {len(runs)} | {statistics.median(mean):.3f} "
                                 f"({min(mean):.3f}-{max(mean):.3f}) | {min(best):.3f} | "
                                 f"{statistics.median(first):.1f} |")

        if self.profiles:
            lines += ["", "=== profiles (f): per rank, the timed calls after the first; times in ms"]
            note_done = False
            for name, out in self.profiles:
                table = [line for line in out.splitlines() if line.startswith("|")]
                note = [line for line in out.splitlines() if line.startswith("GPU memcpy:")]
                bench = [line for line in out.splitlines() if line.startswith("DHIR_BENCH_MAX")]
                lines.append(f"-- {name}: {bench[0] if bench else 'no DHIR_BENCH_MAX'}")
                if note and not note_done:
                    lines.append(note[0])
                    note_done = True
                lines += table
        if len(lines) > REPORT_LIMIT:
            lines = lines[:REPORT_LIMIT] + [f"[report cut at {REPORT_LIMIT} lines; the rest is in the logs zip]"]
        text = "\n".join(lines).replace(str(self.root), "$DHIR_COLAB") + "\n"
        (self.root / "gpu_report.txt").write_text(text)
        with zipfile.ZipFile(self.root / "gpu_logs.zip", "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("gpu_report.txt", text)
            for p in sorted(self.results.rglob("*")):
                if p.is_file() and p.parent != self.progs and p.name != RESULTS_MARKER:
                    z.write(p, p.relative_to(self.root))
            for p in sorted((self.root / "setup_logs").glob("*.log")):
                z.write(p, p.relative_to(self.root))
        return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path(os.environ.get("DHIR_COLAB", "/content/dhir")))
    ap.add_argument("--repo", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[2],
                    help="the DHIR checkout (source and build); default: the one this script is in")
    ap.add_argument("--only", help="run only the checks whose name matches this regex (e.g. '^a/' or 'mlp')")
    ap.add_argument("--iters", type=int, default=5,
                    help="timed calls per model run in check (d); check (g) makes four times as many (default 5)")
    ap.add_argument("--rounds", type=int, default=3, help="runs of each variant in check (g) (default 3)")
    ap.add_argument("--baseline", type=pathlib.Path,
                    help="the checkout (source and build) of an older commit, for check (g); default: DIR/baseline")
    ap.add_argument("--mock", action="store_true", help="link the mock GPU runtime (testing the kit)")
    ap.add_argument("--gpu-arch", default=os.environ.get("DHIR_GPU_ARCH"),
                    help="compile for this architecture (e.g. sm_75 for a T4) instead of the GPU configs' own (sm_61, "
                         "the cluster's); default $DHIR_GPU_ARCH, which setup.sh sets to the Colab GPU's")
    ap.add_argument("--build-timeout", type=int, default=1800)
    ap.add_argument("--run-timeout", type=int, default=900)
    ap.add_argument("--sanitizer-timeout", type=int, default=900)
    args = ap.parse_args()
    if args.gpu_arch and not re.fullmatch(r"sm_\d+", args.gpu_arch):
        ap.error(f"--gpu-arch must be an NVIDIA architecture such as sm_61, not {args.gpu_arch!r}")
    if args.only:
        try:
            args.only = re.compile(args.only)
        except re.error as e:
            ap.error(f"--only {args.only!r} is not a regular expression: {e}")
    runner = Runner(args)
    try:
        runner.run_all()
    finally:
        text = runner.report()
    print("\n" + text, end="")
    print(f"report: {runner.root / 'gpu_report.txt'}; logs: {runner.root / 'gpu_logs.zip'}")
    if not runner.checks:
        print(f"error: --only {args.only.pattern!r} selects no check", file=sys.stderr)
        sys.exit(1)
    sys.exit(0 if all(c.status in ("PASS", "SKIP") for c in runner.checks) else 1)


if __name__ == "__main__":
    main()
