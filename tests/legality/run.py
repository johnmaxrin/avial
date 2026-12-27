#!/usr/bin/env python3
"""Unified legality and soundness test suite for DHIR (stages 1-8).

Build dhir-opt and the CTest targets first. All generated artifacts stay in a
new temporary directory printed at startup, with per-stage subdirectories and
a combined summary.json.

Examples:
  python3 tests/legality/run.py
  python3 tests/legality/run.py --stages 8
  python3 tests/legality/run.py --stages 1,3-5 --skip-native
  python3 tests/legality/run.py --stages 4 --tpacf-only
  python3 tests/legality/run.py --stages 6 --corpus
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import traceback


ROOT = Path(__file__).resolve().parents[2]
LEGALITY_DIR = ROOT / "tests/legality"
BUILD = Path(os.environ.get("DHIR_BUILD_DIR", ROOT / "build")).resolve()
LOCAL_FLAGS = ["--affine-to-dhir", "--std-to-dhir", "--lower-replicate"]
MID_FLAGS = [*LOCAL_FLAGS, "--lower-converge", "--dhir-to-mpi"]
FULL_FLAGS = [*MID_FLAGS, "--lower-to-llvm"]
CORPUS_OPT_FLAGS = ["--uplift-while-to-for", "--profitability-fallback",
                    "--local-histogram", "--local-workshare"]
sys.path.insert(0, str(ROOT / "tests/bench"))
from kernels import SUITES, parse_mlir, verified_corpus
from check_cpu_plans import fast_arm


def corpus_inputs():
    # Keep the historical label used in summaries and artifact names.
    return [("poly" if suite == "polybench" else suite, src)
            for suite, src in verified_corpus()]


@dataclass
class Context:
    args: argparse.Namespace
    out: Path
    omp_lib: Path = field(init=False)
    _corpus_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _corpus_cache: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        # Use the same wrapper, ABI detection and tool search as lit.
        options = os.environ.copy()
        options.setdefault("DHIR_BUILD_DIR", str(self.dhir_opt.parent.parent))
        if self.args.llvm_bin:
            options["DHIR_LLVM_BIN_DIRS"] = str(self.args.llvm_bin)
        values = subprocess.check_output([
            "bash", "-ec", 'source tests/bench/env.sh; printf "%s\\n" "$MLIR_TRANSLATE" '
            '"$OMP_LIBDIR" "$MPICXX" "$MPIRUN" "$DHIR_MPIRUN_FLAGS" "$DHIR_MPI_IMPL" "$RUNTIME"'
        ], cwd=ROOT, text=True, env=options).splitlines()
        translate, omp, self.mpicxx, self.mpirun, flags, self.abi, runtime = values
        self.args.llvm_bin = self.args.llvm_bin or Path(translate).parent
        if os.environ.get("DHIR_EXPECT_MPI_IMPL", self.abi) != self.abi:
            raise RuntimeError(f"unexpected MPI implementation {self.abi}")
        self.omp_lib = Path(omp)
        self.runtime = Path(runtime)
        self.mpi_flags = shlex.split(flags)

    @property
    def dhir_opt(self):
        return self.args.dhir_opt

    @property
    def llvm_bin(self):
        return self.args.llvm_bin

    @property
    def baseline(self):
        return self.args.baseline

    def config(self, p):
        return ROOT / f"tests/configs/system_config_{p}_cpu.json"

    def stage_dir(self, name):
        d = self.out / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def run(self, out_dir, name, command, *, env=None, check=True, failure=False, timeout=180):
        command = [str(x) for x in command]
        if "--lower-to-llvm" in command:
            command.append(f"--mpi-impl={self.abi}")
        with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, env=env, start_new_session=True) as proc:
            try:
                stdout, stderr = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.communicate()
                raise
            result = subprocess.CompletedProcess(command, proc.returncode, stdout, stderr)
        (out_dir / f"{name}.stdout").write_text(result.stdout)
        (out_dir / f"{name}.stderr").write_text(result.stderr)
        (out_dir / f"{name}.command.json").write_text(json.dumps(command) + "\n")
        if failure:
            if result.returncode == 0:
                raise RuntimeError(f"{name}: expected nonzero exit; see {out_dir / (name + '.stderr')}")
        elif check and result.returncode != 0:
            raise RuntimeError(f"{name}: exit {result.returncode}; see {out_dir / (name + '.stderr')}")
        return result

    def lower_to_obj(self, out_dir, label, mlir_text, p, *, flags=FULL_FLAGS,
                     binary=None, extra_flags=(), pre_llvm=None, before_openmp=None, timeout=180):
        """Lower MLIR text through dhir-opt, mlir-translate, and llc to an object file."""
        src_path = out_dir / f"{label}.input.mlir"
        src_path.write_text(mlir_text)
        if before_openmp is not None:
            # These CPU fixtures need the real post-MPI worksharing pass. A worker
            # probe in a saved task would become an unverified remote side effect.
            assert pre_llvm is None and flags == FULL_FLAGS and not extra_flags
            first = [f"--pass-pipeline=builtin.module(dhir-attach-topology{{config={self.config(p)} mpi-impl={self.abi}}},"
                     "dhir-pipeline{affine-to-dhir std-to-dhir lower-replicate lower-converge},"
                     "convert-dhir-to-mpi,dhir-local-workshare)"]
            resume = ["--pass-pipeline=builtin.module(convert-scf-to-openmp,dhir-lower-to-llvm)"]
            patch = before_openmp
        else:
            first = [self.config(p), *extra_flags, *(LOCAL_FLAGS if pre_llvm is not None else flags)]
            resume = [self.config(p), *flags[len(LOCAL_FLAGS):]]
            patch = pre_llvm
        lowered = self.run(out_dir, f"{label}_lower",
                           [binary or self.dhir_opt, src_path, *first],
                           timeout=timeout)
        if patch is not None:
            patched = patch(lowered.stdout)
            mid_path = out_dir / f"{label}.patched.mlir"
            mid_path.write_text(patched)
            lowered = self.run(out_dir, f"{label}_lower2",
                               [binary or self.dhir_opt, mid_path, *resume],
                               timeout=timeout)
        llvm_mlir = out_dir / f"{label}.llvm.mlir"
        llvm_mlir.write_text(lowered.stdout)
        translated = self.run(out_dir, f"{label}_translate",
                              [self.llvm_bin / "mlir-translate", "--mlir-to-llvmir", llvm_mlir],
                              timeout=timeout)
        ll = out_dir / f"{label}.ll"
        ll.write_text(translated.stdout)
        obj = out_dir / f"{label}.o"
        self.run(out_dir, f"{label}_object",
                 [self.llvm_bin / "llc", "-O2", "-relocation-model=pic", "-filetype=obj", ll, "-o", obj],
                 timeout=timeout)
        return lowered, obj

    def link_exe(self, out_dir, label, driver, obj, *, defines=(), extra_objs=(),
                 runner_utils=True, fp_contract_off=False, timeout=180):
        exe = out_dir / label
        cmd = [self.mpicxx, "-O2"]
        if fp_contract_off:
            cmd.append("-ffp-contract=off")
        cmd.extend([*defines, driver, *extra_objs, obj, self.runtime,
                    "-lhwloc", "-lm", f"-L{self.omp_lib}", "-lomp", f"-Wl,-rpath,{self.omp_lib}"])
        if runner_utils:
            llvm_lib = self.llvm_bin.parent / "lib"
            cmd.extend([f"-L{llvm_lib}", "-lmlir_c_runner_utils", f"-Wl,-rpath,{llvm_lib}"])
        cmd.extend(["-o", exe])
        self.run(out_dir, f"{label}_link", cmd, timeout=timeout)
        return exe

    def run_mpi(self, out_dir, label, exe, p, threads, *, check=True, timeout=180):
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE")
        return self.run(out_dir, label,
                        [self.mpirun, *self.mpi_flags, "-n", p, exe],
                        env=env, check=check, timeout=timeout)

    def corpus_llvm(self, suite, src, p, *, binary=None, print_ownership=False):
        """Cache shared full-pipeline corpus lowerings across stages in one invocation."""
        target = binary or self.dhir_opt
        key = (str(target), str(src), p, print_ownership)
        with self._corpus_lock:
            cached = self._corpus_cache.get(key)
        if cached is not None:
            return cached
        cache_dir = self.stage_dir("corpus_cache")
        label = f"{suite}_{src.stem}_p{p}" + ("_base" if binary else "") + ("_own" if print_ownership else "")
        extra = ["--print-ownership"] if print_ownership else []
        res = self.run(cache_dir, label, [target, src, self.config(p), *FULL_FLAGS, *CORPUS_OPT_FLAGS, *extra])
        with self._corpus_lock:
            self._corpus_cache[key] = res
        return res


# ---------------------------------------------------------------------------
# Stage 1: shared range proofs and affine bands
# ---------------------------------------------------------------------------

def _stage1_band_source(loops, raw=False, alias=False):
    axes = ["r", "i"] if loops == 2 else ["r", "i", "j"] if loops == 3 else ["r", "i", "s", "j"]
    shape, indices = ("?", "%i") if loops == 2 else ("?x?", "%i, %j")
    kind = "memref" if raw else "affine"
    extra_arg = f", %b: memref<{shape}xf32>" if alias else ""
    lines = ["module {", f"  func.func @band(%a: memref<{shape}xf32>, %n: index{extra_arg}) {{",
             "    %one = arith.constant 1.0 : f32"]
    lines += [f"    affine.for %{axis} = 0 to %n {{" for axis in axes]
    lines += [f"      %old = {kind}.load %a[{indices}] : memref<{shape}xf32>"]
    if alias:
        lines += [f"      %bias = {kind}.load %b[%r] : memref<{shape}xf32>"]
    lines += [f"      %next = arith.addf %old, {'%bias' if alias else '%one'} : f32",
              f"      {kind}.store %next, %a[{indices}] : memref<{shape}xf32>"]
    lines += ["    }"] * loops
    return "\n".join(lines + ["    return", "  }", "}", ""])


def stage1(ctx):
    out = ctx.stage_dir("stage1")
    summary = {"structural": {}, "native": [], "corpus": []}

    def classify(name, source, binary=None):
        flags = [] if binary else ["--print-affine-band-decisions"]
        r = ctx.run(out, name, [binary or ctx.dhir_opt, source, ctx.config(2), "--affine-to-dhir", *flags])
        return {"replicates": r.stdout.count("dhir.replicate"),
                "legacy_interchanges": r.stderr.count("Interchanged reduction/parallel"),
                "band_interchanges": r.stderr.count("Interchanged affine band"),
                "alias_guard": "with rank-agreed alias guard" in r.stderr and '"dhir.if_disjoint"' in r.stdout}

    for name, count, raw, alias in [("mixed2", 2, True, False),
                                    ("band3", 3, False, False),
                                    ("band4", 4, False, False),
                                    ("may_alias", 2, True, True)]:
        source = out / f"{name}.mlir"
        source.write_text(_stage1_band_source(count, raw, alias))
        result = classify(name, source)
        assert result["band_interchanges"] == 1, (name, result)
        assert result["replicates"] == 1, (name, result)
        if alias:
            assert result["alias_guard"], (name, result)
            # The guard becomes collective only after MPI initialization.
            guarded = ctx.run(out, f"{name}_mpi", [ctx.dhir_opt, source, ctx.config(2), *MID_FLAGS])
            assert re.search(r"mpi\.allreduce\(.*MPI_MIN", guarded.stdout), name
        ctx.run(out, f"{name}_llvm", [ctx.dhir_opt, source, ctx.config(2), *FULL_FLAGS])
        if ctx.baseline:
            result["baseline"] = classify(f"{name}_before", source, ctx.baseline)
        summary["structural"][name] = result
    print("PASS [stage1]: mixed accesses, three/four-loop bands and alias fallback", flush=True)

    mri = classify("mri_q", SUITES["parboil"] / "mri_q.mlir")
    assert mri["band_interchanges"] == 1 and mri["replicates"] == 2, mri
    summary["mri_q"] = mri

    ranges = LEGALITY_DIR / "equivalent_ranges.mlir"
    mismatch = out / "different_ranges.mlir"
    mismatch.write_text(ranges.read_text().replace(
        "%end2 = arith.addi %tmp, %c2", "%end2 = arith.addi %tmp, %c1"))
    summary["ownership"] = {}
    for label, source, binary in [
        ("equivalent", ranges, ctx.dhir_opt),
        ("different", mismatch, ctx.dhir_opt),
        *([("equivalent_before", ranges, ctx.baseline)] if ctx.baseline else []),
    ]:
        r = ctx.run(out, f"ownership_{label}", [binary, source, ctx.config(2), *MID_FLAGS, "--print-ownership"])
        counts = {"allgatherv": r.stdout.count("call @dhir_comm_allgather_rows("),
                  "retained": r.stderr.count("-> RetainOwnedShard")}
        summary["ownership"][label] = counts
        if label == "equivalent":
            assert counts == {"allgatherv": 0, "retained": 4}, counts
            assert r.stderr.count("placement=inline action=defer") == 4
            assert r.stderr.count("placement=exit action=gather") == 4
        if label == "different":
            # Neither upper bound proves full coverage of the dynamic
            # descriptor. A prefix allgather would leave a stale tail.
            assert counts == {"allgatherv": 0, "retained": 0}, counts
            # Both entry fields are seeded in the nonempty preheader.
            before, loop = r.stdout.split("scf.for", 1)
            assert before.count("call @dhir_comm_bcast(") == 2
            assert loop.count("call @dhir_comm_bcast(") == 2
            assert r.stdout.count("mpi.send(") == 2
    print("PASS [stage1]: equivalent shards retain ownership; mismatched shards still communicate", flush=True)

    if not ctx.args.skip_native:
        for kernel in ("ordered_bands", "equivalent_ranges"):
            original = (LEGALITY_DIR / f"{kernel}.mlir").read_text()
            for p in (1, 2, 4):
                label = f"{kernel}_native_p{p}"
                lowered, obj = ctx.lower_to_obj(out, label, original, p,
                                                extra_flags=("--print-affine-band-decisions",))
                if kernel == "ordered_bands":
                    assert "Interchanged affine band (3 loops)" in lowered.stderr
                exe = ctx.link_exe(out, label, LEGALITY_DIR / f"{kernel}_main.cc", obj)
                result = ctx.run_mpi(out, f"{label}_run", exe, p, 2)
                assert "PASS: 10 dynamic shapes" in result.stdout
                summary["native"].append({"kernel": kernel, "ranks": p,
                                          "shapes": 10, "bitwise_equal": True})
                print(f"PASS [stage1]: native {kernel} at P={p}", flush=True)

    if ctx.args.corpus:
        inputs = corpus_inputs()

        def one(item):
            suite, source = item
            label = f"{suite}_{source.stem}"
            row = {"input": str(source.relative_to(ROOT)), "after": classify(label, source),
                   "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
            if ctx.baseline:
                row["before"] = classify(f"{label}_before", source, ctx.baseline)
            for p in (1, 2, 4):
                ctx.corpus_llvm(suite, source, p)
            row["llvm_ranks"] = [1, 2, 4]
            return row

        with ThreadPoolExecutor(max_workers=4) as pool:
            summary["corpus"] = list(pool.map(one, inputs))
        print(f"PASS [stage1]: {len(inputs)} kernels through LLVM at P=1,2,4", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Stage 2: dependence-driven fission and local histogram scheduling
# ---------------------------------------------------------------------------

def stage2(ctx):
    out = ctx.stage_dir("stage2")
    summary = {"structural": {}, "native": [], "corpus": []}

    def classify(binary, source, name, histogram):
        r = ctx.run(out, name, [binary, source, ctx.config(2), *LOCAL_FLAGS,
                                *(["--local-histogram"] if histogram else ["--local-histogram=false"])])
        return {"local_parallel": r.stdout.count("scf.parallel"),
                "private_histograms": r.stdout.count("dhir.local_histogram_private"),
                "histogram_guards": r.stdout.count("dhir.local_histogram_guard"),
                "fissions": r.stderr.count("Distributed an output-owned")}

    refused = ctx.run(out, "fission_dependence",
                      [ctx.dhir_opt, LEGALITY_DIR / "fission_dependence.mlir", ctx.config(2), "--affine-to-dhir"])
    assert "Distributed an output-owned" not in refused.stderr
    summary["rejected_fission_dependence"] = True

    sources = {
        "hybridsort": SUITES["rodinia"] / "hybridsort.mlir",
        "shared_outputs": LEGALITY_DIR / "shared_outputs.mlir",
        "weighted_histogram": LEGALITY_DIR / "weighted_histogram.mlir",
    }
    for name, original in sources.items():
        after = classify(ctx.dhir_opt, original, f"{name}_s2", True)
        summary["structural"][name] = {"after": after}
        if name != "shared_outputs":
            off = classify(ctx.dhir_opt, original, f"{name}_off", False)
            assert after["private_histograms"] == 2 and after["local_parallel"] > off["local_parallel"]
        else:
            assert after["fissions"] == 2
        if name == "hybridsort":
            assert after["histogram_guards"] == 2
        if ctx.baseline:
            summary["structural"][name]["before"] = classify(ctx.baseline, original, f"{name}_before", True)
        if ctx.args.skip_native:
            continue
        text = original.read_text()
        for p in (1, 2, 4):
            label = f"{name}_p{p}"
            _, obj = ctx.lower_to_obj(out, label, text, p, extra_flags=("--local-histogram",))
            exe = ctx.link_exe(out, label, LEGALITY_DIR / f"{name}_main.cc", obj)
            for threads in (1, 2, 4):
                r = ctx.run_mpi(out, f"{label}_t{threads}", exe, p, threads)
                assert "PASS:" in r.stdout
                cases = int(re.search(r"(\d+) cases", r.stdout)[1])
                summary["native"].append({"kernel": name, "ranks": p, "threads": threads, "cases": cases})
            print(f"PASS [stage2]: {name} P={p}, threads=1/2/4", flush=True)

    if ctx.args.corpus:
        inputs = corpus_inputs()

        def one(item):
            suite, source = item
            name = f"{suite}_{source.stem}"
            row = {"input": str(source.relative_to(ROOT)),
                   "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                   "after": classify(ctx.dhir_opt, source, f"{name}_s2", True)}
            if ctx.baseline:
                row["before"] = classify(ctx.baseline, source, f"{name}_before", True)
            for p in (1, 2, 4):
                ctx.corpus_llvm(suite, source, p)
            return row

        with ThreadPoolExecutor(max_workers=4) as pool:
            summary["corpus"] = list(pool.map(one, inputs))
        print(f"PASS [stage2]: {len(inputs)} kernels through LLVM at P=1/2/4", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Stage 3: buffer demand and dataflow ownership plan
# ---------------------------------------------------------------------------

def _stage3_fixtures():
    original = (LEGALITY_DIR / "ownership_chain.mlir").read_text()
    loops = re.findall(r"    scf.for.*?\n    }", original, re.S)
    header = original[:original.index(loops[0])]
    tail = "    return\n  }\n}\n"
    middle = "    %seen = memref.load %a[%c1] : memref<?xf32>\n"
    post = """    %condition = arith.cmpi sgt, %n, %c1 : index
    scf.if %condition {
      %last = arith.subi %n, %c1 : index
      %seen = memref.load %a[%last] : memref<?xf32>
      memref.store %seen, %a[%c0] : memref<?xf32>
    }
"""
    yield "chain", original, 4, 0
    yield "post_reader", header + "\n".join(loops) + "\n" + post + tail, 4, 1
    yield "middle_reader", (header + loops[0] + "\n" + middle +
          loops[1].replace("%two : f32", "%seen : f32") + "\n" + loops[2] + tail), 2, 2
    condition = "    %condition = arith.cmpi sgt, %n, %c4 : index\n"
    yield "conditional_writer", (header + "    %c4 = arith.constant 4 : index\n" + loops[0] + "\n" + condition +
          "    scf.if %condition {\n" + loops[1] + loops[2] + "\n    }\n" + tail), 0, 3
    yield "zero_trip_writer", (header + "    %c2 = arith.constant 2 : index\n" + loops[0] +
          "\n    %trips = arith.remsi %n, %c2 : index\n" +
          "    scf.for %r = %c0 to %trips step %c1 {\n" + loops[1] + loops[2] +
          "\n    }\n" + tail), 0, 4
    yield "different_ranges", (header + loops[0] + "\n" +
          loops[1].replace("%c1 to %n", "%c0 to %n") + "\n" + loops[2] + tail), 0, None
    private_header = header + """    %size = memref.dim %a, %c0 : memref<?xf32>
    %tmp = memref.alloc(%size) : memref<?xf32>
"""
    private_loops = [loops[0].replace("%x, %a[", "%x, %tmp["),
                     loops[1].replace("%a[", "%tmp["),
                     loops[2].replace("memref.load %a[", "memref.load %tmp[")]
    private = private_header + "\n".join(private_loops) + "\n    memref.dealloc %tmp : memref<?xf32>\n" + tail
    yield "private", private, 4, 0
    alias = original.replace("%n: index)", "%n: index, %b: memref<?xf32>)")
    alias = alias.replace("%v = memref.load %a[%i]", "%v = memref.load %b[%i]", 1)
    # The first update has an alias guard and an ordered fallback. The two
    # later updates only use %a and can share owners after a fresh snapshot.
    yield "may_alias", alias, 2, None


def stage3(ctx):
    out = ctx.stage_dir("stage3")
    summary = {"structural": {}, "native": [], "corpus": []}

    def counts(r):
        return {"retained": r.stderr.count("placement=inline action=retain"),
                "sends": len(re.findall(r"\bmpi.send\b", r.stdout)),
                "receives": len(re.findall(r"\bmpi.recv\b", r.stdout)),
                "broadcasts": r.stdout.count("call @dhir_comm_bcast("),
                "allgatherv": r.stdout.count("call @dhir_comm_allgather_rows(")}

    for name, source_text, retained, mode in _stage3_fixtures():
        source = out / f"{name}.mlir"
        source.write_text(source_text)
        result = ctx.run(out, name, [ctx.dhir_opt, source, ctx.config(2), *MID_FLAGS, "--print-ownership"])
        after = counts(result)
        # Three writers, two owners each. Terminal results are observed on
        # root. A serial reader needs the assembled version on every rank,
        # as does each transition between incompatible owner intervals.
        exchanges = 3 - retained // 2
        # The bias is a snapshot of an entry buffer, not an agreed argument.
        # It must be published exactly once, plus the mid-chain snapshot
        # when that scalar feeds a task. Count these separately from fields.
        snapshots = 1 + (name == "middle_reader")
        entry_copies = result.stdout.count("memref.copy %arg")
        assert entry_copies >= 1
        if name == "may_alias":
            arm = fast_arm(result.stdout)
            assert arm.count("mpi.send(") == 1 and "memref.copy %arg2" in arm
            assert result.stdout.index("\n    } else {") < result.stdout.index("memref.copy %arg0")
            assert result.stderr.count("version=2 out=0 guards=0 proposed=RetainOwnedShard") == 2
        preheader = int(name == "zero_trip_writer")
        broadcasts = entry_copies + preheader + snapshots + {"post_reader": 1,
                      "different_ranges": 2}.get(name, 0)
        assert after == {"retained": retained, "sends": exchanges, "receives": exchanges,
                         "broadcasts": broadcasts, "allgatherv": 0}, (name, after)
        row = {"after": after, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
        if ctx.baseline:
            row["before"] = counts(ctx.run(out, f"{name}_before",
                                           [ctx.baseline, source, ctx.config(2), *MID_FLAGS, "--print-ownership"]))
            if retained:
                assert after["sends"] < row["before"]["sends"], (name, row)
        summary["structural"][name] = row
        print(f"PASS [stage3]: {name}: {after}", flush=True)
        if ctx.args.skip_native or mode is None:
            continue
        for p in (1, 2, 4):
            label = f"{name}_p{p}"
            _, obj = ctx.lower_to_obj(out, label, source_text, p)
            exe = ctx.link_exe(out, label, LEGALITY_DIR / "ownership_chain_main.cc", obj,
                               defines=(f"-DCASE_KIND={mode}",))
            for threads in (1, 2, 4):
                r = ctx.run_mpi(out, f"{label}_t{threads}", exe, p, threads)
                assert "PASS: 10 cases" in r.stdout
                summary["native"].append({"kernel": name, "ranks": p, "threads": threads, "cases": 10})
            print(f"PASS [stage3]: native {name} P={p}, threads=1/2/4", flush=True)

    lowered = ctx.run(out, "chain_tasks",
                      [ctx.dhir_opt, LEGALITY_DIR / "ownership_chain.mlir", ctx.config(2), *FULL_FLAGS[:4]]).stdout
    # Insert the observation into the second group, after the first version
    # exists. A read in the first task cannot observe a later version.
    tasks = [m.start() for m in re.finditer(' = "dhir.task"', lowered)]
    assert len(tasks) == 6
    insert = lowered.index('      scf.parallel', tasks[2], tasks[3])
    # A hidden read on the logical descriptor still has to stay inside
    # this owner. Replay the original absolute cuts for the legal case.
    lo, hi = re.search(r'"dhir.task"\([^,]+, %arg0, (%\w+), (%\w+)\)', lowered[tasks[2]:insert]).groups()
    for name, operation, declaration in [
        ("undeclared_read", f"      scf.for %r = {lo} to {hi} step %c1 {{\n"
         "        %hidden = memref.load %arg0[%r] : memref<?xf32>\n      }\n", ""),
        # The first owner may be empty even when a peer writes element 0.
        ("unbounded_read", "      %hidden = memref.load %arg0[%c0] : memref<?xf32>\n", ""),
        ("opaque_task", "      func.call @opaque() : () -> ()\n", "  func.func private @opaque()\n"),
    ]:
        text = lowered[:insert] + operation + lowered[insert:]
        if declaration:
            position = text.index("{\n") + 2
            text = text[:position] + declaration + text[position:]
        source = out / f"{name}.mlir"
        source.write_text(text)
        res = ctx.run(out, name, [ctx.dhir_opt, source, ctx.config(2), "--dhir-to-mpi", "--print-ownership"],
                      check=False)
        if name != "undeclared_read":
            diagnostic = ("cannot establish shard write footprint" if name == "opaque_task" else
                          "cannot prove independence from peer writes")
            assert res.returncode > 0 and diagnostic in res.stderr
            summary["structural"][name] = {"rejected": True}
            continue
        assert res.returncode == 0, res.stderr
        result = counts(res)
        # The inserted read is on logical zero. Gather the previous version
        # before this task, but do not publish it back to all the peers.
        assert res.stderr.count("version=1 out=0 guards=0 proposed=MaterializeOnRoot") == 2
        assert result["broadcasts"] == 1 + res.stdout.count("memref.copy %arg")
        assert result["retained"] == 2 and result["sends"] == result["receives"] == 2
        summary["structural"][name] = {"after": result}
        print(f"PASS [stage3]: {name} refuses new elision", flush=True)

    if ctx.args.corpus:
        inputs = corpus_inputs()

        def one(item):
            suite, source = item
            row = {"input": str(source.relative_to(ROOT)),
                   "sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "ranks": {}}
            for p in (1, 2, 4):
                r = ctx.corpus_llvm(suite, source, p, print_ownership=True)
                entry = {"retained": r.stderr.count("placement=inline action=retain"),
                         "mpi_calls": len(re.findall(r"llvm.call @MPI_", r.stdout))}
                if ctx.baseline:
                    before = ctx.corpus_llvm(suite, source, p, binary=ctx.baseline)
                    entry["before_mpi_calls"] = len(re.findall(r"llvm.call @MPI_", before.stdout))
                    entry["same_mpi_sequence"] = (
                        re.findall(r"llvm.call @(MPI_\w+)", r.stdout) ==
                        re.findall(r"llvm.call @(MPI_\w+)", before.stdout))
                row["ranks"][p] = entry
            return row

        with ThreadPoolExecutor(max_workers=4) as pool:
            summary["corpus"] = list(pool.map(one, inputs))
        print(f"PASS [stage3]: {len(inputs)} kernels through LLVM at P=1/2/4", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Stage 4: exact integer reduction descriptors
# ---------------------------------------------------------------------------

INTEGER_REDUCTION_KINDS = ["addi", "muli", "minsi", "minui", "maxsi", "maxui", "andi", "ori", "xori"]


def stage4(ctx):
    out = ctx.stage_dir("stage4")
    source = LEGALITY_DIR / "integer_reductions.mlir"
    original = source.read_text()
    summary = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
               "structural": {}, "negative": [], "native": [], "corpus": []}

    s2 = ctx.run(out, "descriptors", [ctx.dhir_opt, source, ctx.config(2), *FULL_FLAGS[:4], "--local-histogram"])
    kinds = re.findall(r"partialReduceKinds = \[([^\]]+)\]", s2.stdout)
    assert len(kinds) == 20 and kinds.count('"minsi", "xori"') == 2, kinds
    for kind in INTEGER_REDUCTION_KINDS:
        assert kinds.count(f'"{kind}"') == 2, (kind, kinds)
    summary["structural"] = {
        "reduction_tasks": len(kinds),
        "private_histograms": s2.stdout.count("dhir.local_histogram_private"),
    }
    assert summary["structural"]["private_histograms"] == 22, summary
    # Tiling an independent ordinary output needs no rank-local address
    # predicate. The entire checkpoint must still validate when reloaded.
    assert "memref.extract_aligned_pointer_as_index" not in s2.stdout
    checkpoint = out / "tiled.mlir"
    checkpoint.write_text(s2.stdout)
    ctx.run(out, "reload_tiled", [ctx.dhir_opt, checkpoint, ctx.config(2), "--dhir-to-mpi"])
    if ctx.baseline:
        before = ctx.run(out, "classify_before", [ctx.baseline, source, ctx.config(2), "--affine-to-dhir"])
        summary["structural"]["before_replicates"] = before.stdout.count("dhir.replicate")
    after = ctx.run(out, "classify_after", [ctx.dhir_opt, source, ctx.config(2), "--affine-to-dhir"])
    summary["structural"]["after_replicates"] = after.stdout.count("dhir.replicate")
    assert summary["structural"]["after_replicates"] == 10

    def single(kind):
        return "module {\n" + re.search(r"  func.func @reduce_" + kind + r"\(.*?\n  }", original, re.S)[0] + "\n}\n"

    base = single("minsi")
    negatives = {
        "noninjective_layout": base.replace("memref<?xi32>", "memref<?xi32, strided<[0]>>"),
        "may_alias": base.replace("%bins: index)", "%bins: index, %weights: memref<?xi32>)").replace(
            "%weight = arith.ori %offset, %one : i32", "%weight = memref.load %weights[%i] : memref<?xi32>"),
        "observed_state": base.replace("%next = arith.minsi %old, %weight : i32",
            "%observed = arith.addi %old, %weight : i32\n      %next = arith.minsi %old, %observed : i32"),
        "mixed_combiners": base.replace("memref.store %next, %hist[%bin] : memref<?xi32>",
            "memref.store %next, %hist[%bin] : memref<?xi32>\n"
            "      %again = memref.load %hist[%bin] : memref<?xi32>\n"
            "      %wrong = arith.maxsi %again, %weight : i32\n"
            "      memref.store %wrong, %hist[%bin] : memref<?xi32>"),
        "poison_mul": single("muli").replace("%old, %weight : i32", "%old, %weight overflow<nsw> : i32"),
        "poison_add": single("addi").replace("%old, %weight : i32", "%old, %weight overflow<nuw> : i32"),
    }
    for name, text in negatives.items():
        path = out / f"{name}.mlir"
        path.write_text(text)
        r = ctx.run(out, name, [ctx.dhir_opt, path, ctx.config(2), "--affine-to-dhir"])
        if name == "may_alias":
            # The source predicate remains explicit until schedule lowering.
            assert '"dhir.all_disjoint"' in r.stdout, name
            assert "mpi.allreduce(" not in r.stdout, name
            assert "dhir.serialReplicated" in r.stdout, name
        else:
            assert "dhir.replicate" not in r.stdout, name
        summary["negative"].append(name)

    for name, replacement in [("unknown_kind", '["not_a_reduction"]'), ("wrong_length", "[]")]:
        path = out / f"{name}.mlir"
        path.write_text(s2.stdout.replace('["muli"]', replacement))
        r = ctx.run(out, name, [ctx.dhir_opt, path, ctx.config(2), "--dhir-to-mpi"], failure=True)
        assert "descriptor" in r.stderr, name
        summary["negative"].append(name)

    path = out / "inconsistent_shards.mlir"
    path.write_text(s2.stdout.replace('["muli"]', '["maxsi"]', 1))
    r = ctx.run(out, "inconsistent_shards", [ctx.dhir_opt, path, ctx.config(2), "--dhir-to-mpi"], failure=True)
    assert "inconsistent reduction descriptors" in r.stderr
    summary["negative"].append("inconsistent_shards")
    print("PASS [stage4]: nine algebras, multiple targets, conservative legality and descriptor verification", flush=True)

    if not ctx.args.skip_native:
        native_text = original
        if ctx.args.tpacf_only:
            native_text = (SUITES["parboil"] / "tpacf.mlir").read_text()
            summary["tpacf_sha256"] = hashlib.sha256(native_text.encode()).hexdigest()
        ref_obj = None
        if ctx.args.tpacf_only:
            ref_obj = out / "tpacf_reference.o"
            ctx.run(out, "tpacf_reference",
                    [ctx.llvm_bin / "clang", "-O2", "-ffp-contract=off", "-c",
                     SUITES["parboil"] / "drivers/ref/ref_tpacf.c", "-o", ref_obj])
        driver = LEGALITY_DIR / ("tpacf_reductions_main.cc" if ctx.args.tpacf_only else "integer_reductions_main.cc")
        expected = "PASS: 40 tpacf cases" if ctx.args.tpacf_only else "PASS: 240 integer reduction cases"
        for p in (1, 2, 4):
            for local in ((True,) if ctx.args.tpacf_only else (False, True)):
                label = f"native_p{p}_local{int(local)}"
                flag = "--local-histogram" if local else "--local-histogram=false"
                _, obj = ctx.lower_to_obj(out, label, native_text, p, extra_flags=(flag,))
                exe = ctx.link_exe(out, label, driver, obj,
                                   extra_objs=(ref_obj,) if ref_obj else (), runner_utils=True)
                for threads in ((1, 2, 4) if local else (2,)):
                    r = ctx.run_mpi(out, f"{label}_t{threads}", exe, p, threads)
                    assert expected in r.stdout
                    summary["native"].append({
                        "ranks": p, "local": local, "threads": threads,
                        "cases": 40 if ctx.args.tpacf_only else 240,
                        "kernel": "tpacf" if ctx.args.tpacf_only else "integer_reductions",
                    })
                print(f"PASS [stage4]: native P={p}, local={local}", flush=True)

    if ctx.args.corpus:
        inputs = corpus_inputs()
        census_flags = [*FULL_FLAGS[:4], *CORPUS_OPT_FLAGS]

        def one(item):
            suite, src = item
            row = {"input": str(src.relative_to(ROOT)),
                   "sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "ranks": {}}
            for label, binary in [("after", ctx.dhir_opt), ("before", ctx.baseline)]:
                if binary:
                    census = ctx.run(out, f"{suite}_{src.stem}_census_{label}",
                                     [binary, src, ctx.config(2), *census_flags])
                    row[label] = {"parallel": census.stdout.count("scf.parallel"),
                                  "private": census.stdout.count("dhir.local_histogram_private")}
            for p in (1, 2, 4):
                r = ctx.corpus_llvm(suite, src, p)
                entry = {"mpi_calls": re.findall(r"llvm.call @(MPI_\w+)", r.stdout)}
                if ctx.baseline:
                    b = ctx.corpus_llvm(suite, src, p, binary=ctx.baseline)
                    entry["same_mpi_sequence"] = entry["mpi_calls"] == re.findall(r"llvm.call @(MPI_\w+)", b.stdout)
                row["ranks"][p] = entry
            return row

        with ThreadPoolExecutor(max_workers=4) as pool:
            summary["corpus"] = list(pool.map(one, inputs))
        print(f"PASS [stage4]: {len(inputs)} kernels through LLVM at P=1/2/4", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Stage 5: shared slabs, forward validity, and multi-field halos
# ---------------------------------------------------------------------------

def _stage5_fixtures():
    original = (LEGALITY_DIR / "multifield_stencil.mlir").read_text()
    yield "two_fields", original, True, []
    wide = original.replace("affine.for %i = 1 to affine_map<(d0) -> (d0 - 1)>",
                            "affine.for %i = 2 to affine_map<(d0) -> (d0 - 2)>")
    wide = wide.replace("%c[%i - 1, %j]", "%c[%i - 2, %j]")
    yield "wide_halo", wide, True, ["-DWIDE_HALO=1"]
    copies = re.search(r"    memref.copy %outA, %a.*?memref.copy %outC, %d[^\n]+\n", original, re.S)[0]
    branch = ("    %four = arith.constant 4 : index\n"
              "    %condition = arith.cmpi sgt, %n, %four : index\n"
              "    scf.if %condition {\n" + copies + "    } else {\n" +
              copies.replace("%outC", "%outA") + "    }\n")
    yield "initialized_on_both_paths", original.replace(copies, branch), True, ["-DINITIAL_BRANCH=1"]
    missing = branch.replace(copies.replace("%outC", "%outA"), "")
    yield "missing_initialization_path", original.replace(copies, missing), False, None
    shifted = original.replace("      affine.for %i = 1 to affine_map<(d0) -> (d0 - 1)>(%n) {\n        affine.for %j = 0 to 4 {\n          %nextA",
                               "      affine.for %i = 2 to affine_map<(d0) -> (d0 - 1)>(%n) {\n        affine.for %j = 0 to 4 {\n          %nextA")
    yield "different_owner_ranges", shifted, False, None
    observed = original.replace("    affine.for %t = 0 to %steps {",
        "    %one = arith.constant 1 : index\n    %zero = arith.constant 0 : index\n"
        "    affine.for %t = 0 to %steps {\n"
        "      %observed = memref.load %a[%one, %zero] : memref<?x4xf32>")
    yield "serial_observation", observed, False, None
    changing = original.replace("affine_map<(d0) -> (d0 - 1)>(%n)",
                                "affine_map<(d0, d1) -> (d0 - d1 - 1)>(%n, %t)")
    yield "changing_partition", changing, False, None
    begin = original.index("      affine.for %i", original.index("      affine.for %i") + 1)
    end = original.index("\n    }\n    memref.copy", begin)
    copy_body = original[begin:end]
    conditional = original[:begin] + "      scf.if %condition {\n" + copy_body + "\n      }" + original[end:]
    conditional = conditional.replace("    affine.for %t =",
        "    %four = arith.constant 4 : index\n"
        "    %condition = arith.cmpi sgt, %n, %four : index\n    affine.for %t =")
    yield "conditional_writer", conditional, False, ["-DCONDITIONAL_UPDATE=1"]
    aliased = re.sub(r"    %(a|c) = memref.alloc\(%n\) : memref<\?x4xf32>\n", "", original)
    aliased = re.sub(r"    memref.dealloc %(a|c) : memref<\?x4xf32>\n", "", aliased)
    aliased = re.sub(r"%a\b", "%outA", aliased)
    aliased = re.sub(r"%c\b", "%outC", aliased)
    yield "may_alias_fields", aliased, False, None


def check_deliveries(ctx, out):
    poly = ROOT / "tests/polybench"
    single = (poly / "jacobi.mlir").read_text().replace(
        "affine.for %arg4 = 0 to 5 {",
        "%steps = arith.index_cast %arg0 : i32 to index\n    affine.for %arg4 = 0 to %steps {")
    assert "0 to %steps" in single
    # A replicated reader in the saved fast arm observes element one on
    # both ranks. Neither an output halo nor a root-only gather suffices.
    tasks = ctx.run(out, "single_tasks", [ctx.dhir_opt, poly / "jacobi.mlir",
                    ctx.config(2), *FULL_FLAGS[:4]]).stdout
    marker = "        %subview = memref.subview %arg3[1]"
    assert tasks.count(marker) == 1
    observed = tasks.replace(marker,
        "        %seen = memref.load %arg3[%c1] : memref<?xf32>\n"
        "        memref.store %seen, %arg3[%c0] : memref<?xf32>\n" + marker
    ).replace('scheduleName = "kernel_jacobi"', 'scheduleName = "observed_jacobi"')
    _, observer = ctx.lower_to_obj(out, "serial_reader", observed, 2, flags=FULL_FLAGS[-2:])
    # The copy back to the input is consumed by the next stencil update.
    # A saved deferral hint cannot override that cross-owner dependency
    # when the observer prevents the use of input halos.
    # Select the tasks writing the field by their backing operand. The first
    # printed property may be localOutputs, name or another optional flag.
    copies = r'("dhir\.task"\([^()\n]*, %arg2\) <\{)'
    hinted, count = re.subn(copies, r'\1deferSync, ', observed)
    assert count == 2
    hinted = hinted.replace(
        'scheduleName = "observed_jacobi"', 'scheduleName = "hinted_jacobi"')
    _, deferred = ctx.lower_to_obj(out, "hinted_reader", hinted, 2, flags=FULL_FLAGS[-2:])
    sources = [single, (poly / "2mm.mlir").read_text(),
               (LEGALITY_DIR / "multifield_stencil.mlir").read_text()]
    objects = [ctx.lower_to_obj(out, f"delivery_{index}", text, 2)[1]
               for index, text in enumerate(sources)]
    exe = ctx.link_exe(out, "delivery", LEGALITY_DIR / "multifield_stencil_main.cc",
                       objects[0], extra_objs=[*objects[1:], observer, deferred], runner_utils=True,
                       defines=["-DMEASURE_HALO=1", "-DTRAFFIC_MATRIX=1"], fp_contract_off=True)
    result = ctx.run_mpi(out, "delivery_run", exe, 2, 1)
    assert "PASS: 8 multi-field cases" in result.stdout
    rows = {}
    for line in result.stdout.splitlines():
        if not line.startswith("DELIVERY "):
            continue
        _, name, steps, *counts = line.split()
        sent, bcast, gather, allgather, vote, maps, total, remote = map(int, counts)
        assert total == sent + bcast + gather + allgather + vote + maps, line
        assert maps == (16 if name == "products" else 0), line
        assert vote == (0 if name in ("multi", "narrow") else 8), line
        assert not allgather, line
        # Only 2mm uses dense row gathers. Six of thirteen rows are remote
        # for each of the two caller-visible products.
        assert gather == (6 * (9 + 11) * 4 if name == "products" else 0), line
        assert (name, steps) not in rows
        rows[name, steps] = (sent, bcast, remote)
        print(line, flush=True)
    assert len(rows) == 15
    # With one interior row across two owners, one cannot supply a face.
    # Both input fields need a full refresh each step, in addition to
    # publishing four initial fields and materializing two live final fields
    # once when the loop runs.
    assert rows["narrow", "0"] == (0, 0, 0)
    for steps in (1, 3, 9):
        sent, bcast, remote = rows["narrow", str(steps)]
        # Two of the four final fields are private and dead at exit.
        fields = 2 * steps + 6
        # Only the fallback and final assemblies need point-to-point sends.
        assert bcast == fields * 3 * 4 * 4 and sent == remote == (fields - 4) * 4 * 4, rows
    assert rows["hinted", "5"] == rows["observer", "5"]
    assert rows["observer", "5"][1] >= 5 * 31 * 4
    # Neither these inputs nor the old result carry a replication promise.
    # Snapshot A, B, C and the old D once, plus scalar alpha and beta. The
    # fully overwritten temporary needs no seed or intermediate broadcast.
    inputs = 13 * 7 + 7 * 9 + 9 * 11 + 13 * 11
    assert rows["products", "1"] == (0, (inputs + 2) * 4, 6 * (9 + 11) * 4)
    for name, faces in [("single", 2 * 4), ("multi", (2 + 1) * 4 * 4)]:
        assert rows[name, "0"] == (0, 0, 0)
        first, final, remote = rows[name, "1"]
        # Jacobi starts with a single root seed of the 31-element input.
        # Only the two owned interiors return to root after the loop.
        expected = (256, 6 * 17 * 4 * 4) if name == "multi" else (2 * 14 * 4, 31 * 4)
        assert remote and (first - faces, final) == expected, rows
        for steps in (3, 9):
            sent, bcast, remote = rows[name, str(steps)]
            assert remote and bcast == final and sent - first == (steps - 1) * faces, rows
    return result.stdout.splitlines()


def stage5(ctx):
    out = ctx.stage_dir("stage5")
    summary = {"structural": {}, "native": [], "corpus": []}

    def run_native(text, label, binary, defines, p, thread_counts, cases, flags=FULL_FLAGS,
                   pre_llvm=None):
        _, obj = ctx.lower_to_obj(out, label, text, p, flags=flags, binary=binary,
                                  pre_llvm=pre_llvm)
        exe = ctx.link_exe(out, label, LEGALITY_DIR / "multifield_stencil_main.cc", obj,
                           defines=defines, runner_utils=True, fp_contract_off=True)
        results = []
        for threads in thread_counts:
            r = ctx.run_mpi(out, f"{label}_t{threads}", exe, p, threads)
            assert f"PASS: {cases} multi-field cases" in r.stdout
            results.append(r)
        return results

    for name, text, resident, defines in ([] if ctx.args.measure_only else _stage5_fixtures()):
        src = out / f"{name}.mlir"
        src.write_text(text)
        r = ctx.run(out, name, [ctx.dhir_opt, src, ctx.config(2), *MID_FLAGS, "--print-ownership"])
        active = "[residency] checked multi-field loop:" in r.stderr
        assert active == resident, (name, active, resident)
        demands = re.findall(r"\[halo-demand\].*left=(\d+) right=(\d+)", r.stderr)
        if resident or name in ("conditional_writer", "different_owner_ranges", "changing_partition"):
            assert r.stderr.count("placement=preheader action=refresh fields=4") == 1, name
        if name == "missing_initialization_path":
            assert "placement=preheader" not in r.stderr, name
        if resident:
            assert demands.count(("1", "1")) == 2, (name, demands)
            assert demands.count(("2" if name == "wide_halo" else "1", "0")) == 2, (name, demands)
        row = {"resident": active, "demands": demands, "sha256": hashlib.sha256(text.encode()).hexdigest()}
        if ctx.baseline:
            b = ctx.run(out, f"{name}_before", [ctx.baseline, src, ctx.config(2), *MID_FLAGS, "--print-ownership"])
            row["before_mpi_sites"] = len(re.findall(r"\bmpi.(?:send|recv)\b", b.stdout))
            row["after_mpi_sites"] = len(re.findall(r"\bmpi.(?:send|recv)\b", r.stdout))
        summary["structural"][name] = row
        print(f"PASS [stage5]: {name}, resident={active}", flush=True)
        if ctx.args.skip_native or defines is None:
            continue
        for p in (1, 2, 4):
            run_native(text, f"{name}_p{p}", ctx.dhir_opt, defines, p, (1, 2, 4), 28)
            for threads in (1, 2, 4):
                summary["native"].append({"kernel": name, "ranks": p, "threads": threads, "cases": 28})
            print(f"PASS [stage5]: native {name} P={p}", flush=True)

    if not ctx.args.measure_only:
        task_ir = ctx.run(out, "tasks",
                          [ctx.dhir_opt, LEGALITY_DIR / "multifield_stencil.mlir", ctx.config(2), *FULL_FLAGS[:4]]).stdout
        # Append a separate writer to an external argument and a serial
        # reader through a second argument that may alias it. This refresh
        # must leave the preceding private four-buffer loop resident.
        targets = re.findall(r'target = (#dlti.target_device_spec<[^\n]+?>)\}', task_ir)
        assert len(targets) == 4
        side = ""
        for node, target in enumerate(targets[:2]):
            side += f'''    %piece{node} = memref.subview %arg0[{node}, 0] [1, 4] [1, 1] : memref<?x4xf32> to memref<1x4xf32, strided<[4, 1], offset: {4 * node}>>
    %side{node} = "dhir.task"(%piece{node}, %arg0) <{{name = "{node}", needBroadcast = false, operandSegmentSizes = array<i32: 0, 1, 1, 0>, outRanges = array<i64: {node}, {node + 1}>, outputPartitionDims = array<i64: 0>, shardGroup = 3 : i64, target = {target}}}> ({{
    ^bb0(%row: memref<1x4xf32, strided<[4, 1], offset: {4 * node}>>):
      memref.store %cst, %piece{node}[%c0, %c0] : memref<1x4xf32, strided<[4, 1], offset: {4 * node}>>
      "dhir.yield"() : () -> ()
    }}) {{repId = 3 : i64}} : (memref<1x4xf32, strided<[4, 1], offset: {4 * node}>>, memref<?x4xf32>) -> !dhir.taskref
'''
        side += "    %seen = memref.load %arg1[%c1, %c0] : memref<?x4xf32>\n"
        src = out / "unrelated_alias.mlir"
        anchor = "    memref.dealloc %alloc :"
        assert task_ir.count(anchor) == 1
        src.write_text(task_ir.replace(anchor, side + anchor))
        r = ctx.run(out, "unrelated_alias", [ctx.dhir_opt, src, ctx.config(2),
                                             "--dhir-to-mpi", "--print-ownership"])
        assert "[residency] checked multi-field" in r.stderr
        assert r.stderr.count("placement=exit") == 8
        assert r.stderr.count("reason=memref.load placement=inline action=refresh") == 2
        assert r.stdout.rindex("call @dhir_comm_bcast(") < r.stdout.rindex("memref.load %arg1[")
        summary["structural"]["unrelated_alias"] = {"resident": True, "refresh": True}
        print("PASS [stage5]: independent alias refresh beside resident stencil", flush=True)

        match = re.search(r'(    scf.for [^\n]+ {\n)(.*?)(\n    }\n(?:    "dhir\.observe"[^\n]*\n)?    memref.copy)', task_ir, re.S)
        # A complete reaching copy is insufficient if a later serial effect
        # uses or clobbers the replaced peer version. A peer must also have
        # a coherent version of each input read alongside a published field.
        before_body = task_ir[:match.start(2)]
        after_body = task_ir[match.start(2):]
        serial = "serial effect conflicts with private loop input publication"
        peer = task_ir.index(' = "dhir.task"', task_ir.index(' = "dhir.task"') + 1)
        load = task_ir.index("memref.load %alloc[", peer)
        mixed = task_ir[:load] + task_ir[load:].replace("memref.load %alloc[", "memref.load %arg0[", 1)
        for name, invalid, reason in [
            ("serial_clobber", before_body +
             "      memref.copy %arg0, %alloc : memref<?x4xf32> to memref<?x4xf32>\n" + after_body, serial),
            ("live_local_reader", before_body +
             "      %seen = memref.load %alloc[%c0, %c0] : memref<?x4xf32>\n"
             "      memref.store %seen, %arg0[%c0, %c0] : memref<?x4xf32>\n" + after_body, serial),
            ("mixed_peer_inputs", mixed, "cannot mix published and unproved loop inputs"),
        ]:
            src = out / f"{name}.mlir"
            src.write_text(invalid)
            r = ctx.run(out, name, [ctx.dhir_opt, src, ctx.config(2), "--dhir-to-mpi"], failure=True)
            assert reason in r.stderr, (name, r.stderr)
            summary["structural"][name] = {"rejected": True}

        conditional = (task_ir[:match.start()] +
            "    %four_stage5 = arith.constant 4 : index\n"
            "    %condition_stage5 = arith.cmpi sgt, %arg2, %four_stage5 : index\n" +
            match[1] + "      scf.if %condition_stage5 {\n" + match[2] + "\n      }" +
            match[3] + task_ir[match.end():])
        src = out / "conditional_tasks.mlir"
        src.write_text(conditional)
        r = ctx.run(out, "conditional_tasks", [ctx.dhir_opt, src, ctx.config(2), "--dhir-to-mpi", "--print-ownership"])
        assert "[residency] checked" not in r.stderr and "mpi.send" in r.stdout
        assert r.stderr.count("placement=preheader action=refresh fields=4") == 1
        summary["structural"]["conditional_tasks"] = {"resident": False, "has_mpi": True}
        if not ctx.args.skip_native:
            run_native(conditional, "conditional_tasks_p2", ctx.dhir_opt,
                       ["-DCONDITIONAL_UPDATE=1"], 2, (2,), 28, FULL_FLAGS[-2:])
            summary["native"].append({"kernel": "conditional_tasks", "ranks": 2, "threads": 2, "cases": 28})
        print("PASS [stage5]: conditional task groups keep synchronization inside their branch", flush=True)

    if not ctx.args.skip_native and (ctx.baseline or ctx.args.measure_only):
        text = (LEGALITY_DIR / "multifield_stencil.mlir").read_text()

        def eager(tasks):
            # Keep the same code, cuts and runtime. Removing just the halo
            # descriptors makes the consumer exchange full results each step.
            assert "stencilPartitionDim" in tasks
            return re.sub(r"(?:haloLeft|haloRight|stencilPartitionDim) = [0-9]+ : i64, "
                          r"|\bstencil, |\bdeferSync, ", "", tasks)

        traffic = {}
        for arm, binary in [("after", ctx.dhir_opt), ("before", ctx.baseline or ctx.dhir_opt)]:
            patch = eager if arm == "before" and not ctx.baseline else None
            r = run_native(text, f"traffic_{arm}", binary, ["-DMEASURE_HALO=1"], 2,
                           (2,), 1, pre_llvm=patch)[0]
            values = re.search(r"TRAFFIC payload=(\d+) sends=(\d+) broadcasts=(\d+)", r.stdout)
            traffic[arm] = dict(zip(("payload_bytes", "sends", "broadcasts"), map(int, values.groups())))
        assert traffic["after"]["payload_bytes"] < traffic["before"]["payload_bytes"], traffic
        summary["traffic"] = traffic
        print(f"PASS [stage5]: measured MPI payload: {traffic}", flush=True)
        if ctx.args.measure_only:
            summary["deliveries"] = check_deliveries(ctx, out)

    if ctx.args.corpus:
        inputs = corpus_inputs()

        def one(item):
            suite, src = item
            row = {"input": str(src.relative_to(ROOT)),
                   "sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "ranks": {}}
            for p in (1, 2, 4):
                r = ctx.corpus_llvm(suite, src, p, print_ownership=True)
                entry = {"resident": r.stderr.count("[residency] checked"),
                         "mpi_calls": re.findall(r"llvm.call @(MPI_\w+)", r.stdout)}
                if ctx.baseline:
                    b = ctx.corpus_llvm(suite, src, p, binary=ctx.baseline)
                    entry["same_mpi_sequence"] = entry["mpi_calls"] == re.findall(r"llvm.call @(MPI_\w+)", b.stdout)
                row["ranks"][p] = entry
            return row

        with ThreadPoolExecutor(max_workers=4) as pool:
            summary["corpus"] = list(pool.map(one, inputs))
        print(f"PASS [stage5]: {len(inputs)} kernels through LLVM at P=1/2/4", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Stage 6: shared scalar summaries and local worksharing
# ---------------------------------------------------------------------------

def _stage6_fixture(depth, permuted=False):
    typ = "memref<?x?xf32>" if depth == 2 else "memref<?x?x?xf32>"
    indices = "%i, %j" if depth == 2 else "%i, %k, %j" if permuted else "%i, %j, %k"
    lines = ["module {", f"func.func @local_workshare(%a: {typ}, %n: index, %m: index, %width: index) {{",
             "%one = arith.constant 0.125 : f32", "%zero = arith.constant 0 : index",
             "%c1 = arith.constant 1 : index", "%big = arith.constant 1.0e20 : f32",
             "%negative = arith.constant -1.0e20 : f32", "%last = arith.constant 3.25 : f32",
             "affine.for %i = 0 to %n {",
             "affine.for %j = 1 to affine_map<(d0) -> (d0 - 1)>(%m) {"]
    if depth > 2:
        lines += ["affine.for %k = 0 to %width {"]
    if depth == 4:
        lines += ["affine.for %t = 0 to 3 {", "%first = arith.cmpi eq, %t, %zero : index",
                  "%second = arith.cmpi eq, %t, %c1 : index",
                  "%tail = arith.select %second, %negative, %last : f32",
                  "%contribution = arith.select %first, %big, %tail : f32"]
    lines += [f"%old = affine.load %a[{indices}] : {typ}",
              f"%next = arith.addf %old, {'%contribution' if depth == 4 else '%one'} : f32",
              f"affine.store %next, %a[{indices}] : {typ}"]
    lines += ["}"] * depth
    return "\n".join(lines + ["return", "}", "}", ""])


def _instrument_workers(text):
    """Instrument only after legality and rewriting so calls cannot authorize a schedule."""
    inserts = []
    for match in re.finditer(r"scf.parallel[^\n]*\{\n", text):
        nesting, cursor = 1, match.end()
        while nesting:
            if text[cursor] == "{":
                nesting += 1
            if text[cursor] == "}":
                nesting -= 1
            cursor += 1
        if text[cursor:].startswith(" {dhir.local_workshare_general}"):
            inserts.append(match.end())
    assert inserts, "No new worksharing loop to instrument"
    for position in reversed(inserts):
        text = text[:position] + "          func.call @stage6_worker() : () -> ()\n" + text[position:]
    position = text.index("  func.func ")
    return text[:position] + "  func.func private @stage6_worker()\n" + text[position:]


def stage6(ctx):
    out = ctx.stage_dir("stage6")
    summary = {"structural": {}, "native": [], "corpus": []}

    cases = [] if ctx.args.guards_only else [
        ("pointwise2", 2, False),
        ("inplace3", 3, False),
        ("permuted3", 3, True),
        ("ordered4", 4, False),
    ]
    for name, depth, permuted in cases:
        text = _stage6_fixture(depth, permuted)
        source = out / f"{name}.mlir"
        source.write_text(text)
        r = ctx.run(out, name, [ctx.dhir_opt, source, ctx.config(2), *LOCAL_FLAGS,
                                "--local-workshare", "--print-local-workshare-decisions"])
        count = r.stdout.count("{dhir.local_workshare_general}")
        assert count == 2, (name, count)
        row = {"general_schedules": count, "sha256": hashlib.sha256(text.encode()).hexdigest()}
        if ctx.baseline:
            before = ctx.run(out, f"{name}_before", [ctx.baseline, source, ctx.config(2), *LOCAL_FLAGS, "--local-workshare"])
            row["before_general_schedules"] = before.stdout.count("{dhir.local_workshare_general}")
            row["before_legacy_schedules"] = before.stdout.count("{dhir.local_rows}")
        summary["structural"][name] = row
        print(f"PASS [stage6]: {name} exposes {count} new local schedules", flush=True)
        if ctx.args.skip_native:
            continue
        for enabled in (False, True):
            for p in (1, 2, 4):
                label = f"{name}_on{int(enabled)}_p{p}"
                _, obj = ctx.lower_to_obj(
                    out, label, text, p, extra_flags=() if enabled else ("--local-workshare=false",),
                    before_openmp=_instrument_workers if enabled else None,
                )
                exe = ctx.link_exe(
                    out, label, LEGALITY_DIR / "local_workshare_main.cc", obj,
                    defines=(f"-DDEPTH={depth}", f"-DPERMUTED={int(permuted)}", f"-DENABLED={int(enabled)}"),
                    fp_contract_off=True,
                )
                for threads in ((1, 2, 4) if enabled else (2,)):
                    result = ctx.run_mpi(out, f"{label}_t{threads}", exe, p, threads)
                    assert "PASS: 14 worksharing cases" in result.stdout
                    summary["native"].append({
                        "kernel": name, "enabled": enabled, "ranks": p,
                        "threads": threads, "cases": 14, "result": result.stdout.strip(),
                    })
                print(f"PASS [stage6]: native {name} enabled={enabled} P={p}", flush=True)

    if not ctx.args.skip_native:
        guards_text = (LEGALITY_DIR / "local_workshare_guards.mlir").read_text()
        _, obj = ctx.lower_to_obj(out, "guards", guards_text, 1, before_openmp=_instrument_workers)
        exe = ctx.link_exe(out, "guards", LEGALITY_DIR / "local_workshare_guards_main.cc", obj)
        for threads in (1, 2, 4):
            result = ctx.run_mpi(out, f"guards_t{threads}", exe, 1, threads)
            assert "PASS: 36 layout/alias cases" in result.stdout
            summary["native"].append({"kernel": "layout_alias_guards", "ranks": 1, "threads": threads, "cases": 36})
        print("PASS [stage6]: layout/alias fallback and supported padded layouts", flush=True)

    if ctx.args.corpus:
        inputs = corpus_inputs()

        def one(item):
            suite, src = item
            row = {"input": str(src.relative_to(ROOT)),
                   "sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "ranks": {}}
            for p in (1, 2, 4):
                label = f"{src.parent.parent.name}_{src.stem}_p{p}"
                local = ctx.run(out, f"{label}_local",
                                [ctx.dhir_opt, src, ctx.config(p), *LOCAL_FLAGS, *CORPUS_OPT_FLAGS,
                                 "--print-local-workshare-decisions"])
                after = ctx.corpus_llvm(suite, src, p).stdout
                entry = {
                    "general_schedules": local.stdout.count("{dhir.local_workshare_general}"),
                    "legacy_schedules": local.stdout.count("{dhir.local_rows}"),
                    "decisions": re.findall(r"\[local-workshare\] ([^\n]+)", local.stderr),
                    "mpi_calls": re.findall(r"llvm.call @(MPI_\w+)", after),
                }
                if ctx.baseline:
                    before = ctx.corpus_llvm(suite, src, p, binary=ctx.baseline).stdout
                    entry["same_mpi_sequence"] = entry["mpi_calls"] == re.findall(r"llvm.call @(MPI_\w+)", before)
                    entry["same_llvm"] = after == before
                row["ranks"][p] = entry
            return row

        with ThreadPoolExecutor(max_workers=4) as pool:
            summary["corpus"] = list(pool.map(one, inputs))
        print(f"PASS [stage6]: {len(inputs)} kernels through LLVM at P=1/2/4", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Stage 7: SCC distribution, integer select min/max, and alias guard edge cases
# ---------------------------------------------------------------------------

_STAGE7_MEMREF_HELPER = r"""
#include <mpi.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>


template <typename T>
struct MR1 { T *alloc, *aligned; int64_t off, size, stride; };
template <typename T>
struct MR2 { T *alloc, *aligned; int64_t off, s0, s1, st0, st1; };
"""

_STAGE7_CASES = {
    "scc_war_hazard": (
        """module {
  func.func @kernel(%a: memref<?xf32>, %out: memref<1xf32>, %n: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %z = arith.constant 0.0 : f32
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (f32) {
      %cond = arith.cmpf oge, %acc, %z : f32
      %na = scf.if %cond -> (f32) {
        %old = memref.load %a[%i] : memref<?xf32>
        %s = arith.addf %acc, %old : f32
        scf.yield %s : f32
      } else {
        scf.yield %acc : f32
      }
      %iv = arith.index_cast %i : index to i64
      %new = arith.sitofp %iv : i64 to f32
      memref.store %new, %a[%i] : memref<?xf32>
      scf.yield %na : f32
    }
    memref.store %r, %out[%c0] : memref<1xf32>
    return
  }
}
""",
        _STAGE7_MEMREF_HELPER + r"""
extern "C" void kernel(float*, float*, int64_t, int64_t, int64_t,
                       float*, float*, int64_t, int64_t, int64_t, int64_t);
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank = 0; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const int64_t n = 8;
  std::vector<float> a(n);
  float out = -999.0f;
  float want_sum = 0.0f;
  for (int64_t i = 0; i < n; ++i) { a[i] = float(10 * (i + 1)); want_sum += a[i]; }
  kernel(a.data(), a.data(), 0, n, 1, &out, &out, 0, 1, 1, n);
  int bad = (std::fabs(out - want_sum) > 1e-4f);
  for (int64_t i = 0; i < n; ++i) bad |= (std::fabs(a[i] - float(i)) > 1e-4f);
  if (rank == 0) printf("got_sum=%.1f want_sum=%.1f bad=%d\n", out, want_sum, bad);
  MPI_Finalize();
  return bad ? 1 : 0;
}
""",
        (1, 2),
    ),
    "scc_stride0_layout": (
        """module {
  func.func @kernel(%a: memref<?x?xf32, strided<[0, 1]>>, %out: memref<1xf32>, %n: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %z = arith.constant 0.0 : f32
    %b = memref.alloc(%n) : memref<?xf32>
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (f32) {
      %v = memref.load %a[%i, %c0] : memref<?x?xf32, strided<[0, 1]>>
      memref.store %v, %b[%i] : memref<?xf32>
      %iv = arith.index_cast %i : index to i64
      %new = arith.sitofp %iv : i64 to f32
      %sum = arith.addf %acc, %new : f32
      memref.store %sum, %a[%i, %c0] : memref<?x?xf32, strided<[0, 1]>>
      scf.yield %sum : f32
    }
    %chk = scf.for %i = %c0 to %n step %c1 iter_args(%s = %z) -> (f32) {
      %w = memref.load %b[%i] : memref<?xf32>
      %iv = arith.index_cast %i : index to i64
      %wt = arith.sitofp %iv : i64 to f32
      %p = arith.mulf %w, %wt : f32
      %ns = arith.addf %s, %p : f32
      scf.yield %ns : f32
    }
    memref.dealloc %b : memref<?xf32>
    memref.store %chk, %out[%c0] : memref<1xf32>
    return
  }
}
""",
        _STAGE7_MEMREF_HELPER + r"""
extern "C" void kernel(float*, float*, int64_t, int64_t, int64_t, int64_t, int64_t,
                       float*, float*, int64_t, int64_t, int64_t, int64_t);
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank = 0; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const int64_t n = 6;
  float cell = 100.0f;
  float want = 0.0f, sum = 0.0f;
  for (int64_t i = 0; i < n; ++i) {
    want += cell * float(i);
    sum += float(i);
    cell = sum;
  }
  float a = 100.0f, out = -999.0f;
  kernel(&a, &a, 0, n, 1, 0, 1, &out, &out, 0, 1, 1, n);
  int bad = (std::fabs(out - want) > 1e-3f);
  if (rank == 0) printf("got_chk=%.1f want_chk=%.1f bad=%d\n", out, want, bad);
  MPI_Finalize();
  return bad ? 1 : 0;
}
""",
        (1, 2),
    ),
    "scc_nonzero_lb_gather": (
        """module {
  func.func @kernel(%a: memref<16xf32>, %b: memref<16xf32>, %out: memref<1xf32>) {
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c12 = arith.constant 12 : index
    %c1 = arith.constant 1 : index
    %z = arith.constant 0.0 : f32
    %r = scf.for %i = %c4 to %c12 step %c1 iter_args(%acc = %z) -> (f32) {
      %v = memref.load %b[%i] : memref<16xf32>
      memref.store %v, %a[%i] : memref<16xf32>
      %na = arith.addf %acc, %v : f32
      scf.yield %na : f32
    }
    memref.store %r, %out[%c0] : memref<1xf32>
    return
  }
}
""",
        _STAGE7_MEMREF_HELPER + r"""
extern "C" void kernel(float*, float*, int64_t, int64_t, int64_t,
                       float*, float*, int64_t, int64_t, int64_t,
                       float*, float*, int64_t, int64_t, int64_t);
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank = 0; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  std::vector<float> a(16, -9.0f), b(16);
  for (int i = 0; i < 16; ++i) b[i] = float(100 + i);
  float out = -999.0f;
  kernel(a.data(), a.data(), 0, 16, 1,
         b.data(), b.data(), 0, 16, 1,
         &out, &out, 0, 1, 1);
  float want_sum = 0.0f;
  int bad = 0;
  for (int i = 4; i < 12; ++i) want_sum += b[i];
  if (std::fabs(out - want_sum) > 1e-4f) bad = 1;
  if (rank == 0) {
    for (int i = 0; i < 16; ++i) {
      float want = (i >= 4 && i < 12) ? b[i] : -9.0f;
      if (std::fabs(a[i] - want) > 1e-4f) {
        printf("  a[%d]=%.1f want=%.1f\n", i, a[i], want);
        bad = 1;
      }
    }
    printf("got_sum=%.1f want_sum=%.1f bad=%d\n", out, want_sum, bad);
  }
  MPI_Finalize();
  return bad ? 1 : 0;
}
""",
        (2, 4),
    ),
    "scc_strided_write_gather": (
        """module {
  func.func @kernel(%a: memref<?xf32>, %b: memref<?xf32>, %out: memref<1xf32>, %n: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %z = arith.constant 0.0 : f32
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (f32) {
      %v = memref.load %b[%i] : memref<?xf32>
      %idx = arith.muli %i, %c3 : index
      memref.store %v, %a[%idx] : memref<?xf32>
      %na = arith.addf %acc, %v : f32
      scf.yield %na : f32
    }
    memref.store %r, %out[%c0] : memref<1xf32>
    return
  }
}
""",
        _STAGE7_MEMREF_HELPER + r"""
extern "C" void kernel(float*, float*, int64_t, int64_t, int64_t,
                       float*, float*, int64_t, int64_t, int64_t,
                       float*, float*, int64_t, int64_t, int64_t, int64_t);
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank = 0; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const int64_t n = 8;
  std::vector<float> a(3 * n, -7.0f), b(n), want(3 * n, -7.0f);
  float want_sum = 0.0f, out = -999.0f;
  for (int64_t i = 0; i < n; ++i) {
    b[i] = float(50 + i);
    want[3 * i] = b[i];
    want_sum += b[i];
  }
  kernel(a.data(), a.data(), 0, 3 * n, 1,
         b.data(), b.data(), 0, n, 1,
         &out, &out, 0, 1, 1, n);
  int bad = (std::fabs(out - want_sum) > 1e-4f);
  if (rank == 0) {
    for (int64_t i = 0; i < 3 * n; ++i) {
      if (std::fabs(a[i] - want[i]) > 1e-4f) {
        printf("  a[%ld]=%.1f want=%.1f\n", (long)i, a[i], want[i]);
        bad = 1;
      }
    }
    printf("got_sum=%.1f want_sum=%.1f bad=%d\n", out, want_sum, bad);
  }
  MPI_Finalize();
  return bad ? 1 : 0;
}
""",
        (2,),
    ),
    "scc_i1_index_crossing": (
        """module {
  func.func @kernel(%a: memref<?xi32>, %out: memref<1xi64>, %n: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c0_i32 = arith.constant 0 : i32
    %c0_i64 = arith.constant 0 : i64
    %c7 = arith.constant 7 : index
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0_i64) -> (i64) {
      %v = scf.for %k = %c0 to %c2 step %c1 iter_args(%s = %c0_i32) -> (i32) {
        %e = memref.load %a[%i] : memref<?xi32>
        %ns = arith.addi %s, %e : i32
        scf.yield %ns : i32
      }
      %pos = arith.cmpi sgt, %v, %c0_i32 : i32
      %off = arith.addi %i, %c7 : index
      %na = scf.if %pos -> (i64) {
        %inc = arith.index_cast %off : index to i64
        %s = arith.addi %acc, %inc : i64
        scf.yield %s : i64
      } else {
        scf.yield %acc : i64
      }
      scf.yield %na : i64
    }
    memref.store %r, %out[%c0] : memref<1xi64>
    return
  }
}
""",
        _STAGE7_MEMREF_HELPER + r"""
extern "C" void kernel(int32_t*, int32_t*, int64_t, int64_t, int64_t,
                       int64_t*, int64_t*, int64_t, int64_t, int64_t, int64_t);
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank = 0; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const int64_t n = 16;
  std::vector<int32_t> a(n);
  int64_t want = 0, out = -999;
  for (int64_t i = 0; i < n; ++i) {
    a[i] = (i % 3 == 0) ? 1 : -1;
    if (a[i] > 0) want += (i + 7);
  }
  kernel(a.data(), a.data(), 0, n, 1, &out, &out, 0, 1, 1, n);
  int bad = (out != want);
  if (rank == 0) printf("got=%ld want=%ld bad=%d\n", (long)out, (long)want, bad);
  MPI_Finalize();
  return bad ? 1 : 0;
}
""",
        (1, 2),
    ),
    "select_minmax_scf": (
        """module {
  func.func @kernel(%bins: memref<8xi32>, %vals: memref<?xi32>,
                    %mins: memref<4xi32>, %maxs: memref<4xi32>, %n: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    scf.for %i = %c0 to %n step %c1 {
      %b_i32 = memref.load %bins[%i] : memref<8xi32>
      %b = arith.index_cast %b_i32 : i32 to index
      %v = memref.load %vals[%i] : memref<?xi32>
      %cur_min = memref.load %mins[%b] : memref<4xi32>
      %lt = arith.cmpi slt, %v, %cur_min : i32
      %new_min = arith.select %lt, %v, %cur_min : i32
      memref.store %new_min, %mins[%b] : memref<4xi32>
      %cur_max = memref.load %maxs[%b] : memref<4xi32>
      %gt = arith.cmpi sgt, %v, %cur_max : i32
      %new_max = arith.select %gt, %v, %cur_max : i32
      memref.store %new_max, %maxs[%b] : memref<4xi32>
    }
    return
  }
}
""",
        _STAGE7_MEMREF_HELPER + r"""
extern "C" void kernel(int32_t*, int32_t*, int64_t, int64_t, int64_t,
                       int32_t*, int32_t*, int64_t, int64_t, int64_t,
                       int32_t*, int32_t*, int64_t, int64_t, int64_t,
                       int32_t*, int32_t*, int64_t, int64_t, int64_t,
                       int64_t);
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank = 0; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const int64_t n = 8;
  int32_t bins[8] = {0, 1, 2, 0, 1, 3, 2, 0};
  int32_t vals[8] = {5, -3, 12, -9, 7, 4, 2, 11};
  int32_t mins[4] = {100, 100, 100, 100};
  int32_t maxs[4] = {-100, -100, -100, -100};
  int32_t wmin[4] = {100, 100, 100, 100};
  int32_t wmax[4] = {-100, -100, -100, -100};
  for (int64_t i = 0; i < n; ++i) {
    if (vals[i] < wmin[bins[i]]) wmin[bins[i]] = vals[i];
    if (vals[i] > wmax[bins[i]]) wmax[bins[i]] = vals[i];
  }
  kernel(bins, bins, 0, 8, 1,
         vals, vals, 0, n, 1,
         mins, mins, 0, 4, 1,
         maxs, maxs, 0, 4, 1, n);
  int bad = 0;
  if (rank == 0) {
    for (int b = 0; b < 4; ++b) {
      if (mins[b] != wmin[b] || maxs[b] != wmax[b]) {
        printf("  bin %d: min=%d(want %d) max=%d(want %d)\n",
               b, mins[b], wmin[b], maxs[b], wmax[b]);
        bad = 1;
      }
    }
    printf("select_minmax_scf bad=%d\n", bad);
  }
  MPI_Finalize();
  return bad ? 1 : 0;
}
""",
        (1, 2, 4),
    ),
    "alias_guard_native": (
        """module {
  func.func @kernel(%a: memref<?xf32>, %b: memref<?xf32>, %n: index) {
    affine.for %r = 0 to %n {
      affine.for %i = 0 to %n {
        %x = memref.load %a[%i] : memref<?xf32>
        %y = memref.load %b[%r] : memref<?xf32>
        %z = arith.addf %x, %y : f32
        memref.store %z, %a[%i] : memref<?xf32>
      }
    }
    return
  }
}
""",
        _STAGE7_MEMREF_HELPER + r"""
extern "C" void kernel(float*, float*, int64_t, int64_t, int64_t,
                       float*, float*, int64_t, int64_t, int64_t, int64_t);
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank = 0; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const int64_t n = 8;
  int bad = 0;
  {
    std::vector<float> a(n), b(n), wa(n), wb(n);
    for (int64_t i = 0; i < n; ++i) { a[i] = wa[i] = float(i + 1); b[i] = wb[i] = float(2 * i + 3); }
    for (int64_t r = 0; r < n; ++r)
      for (int64_t i = 0; i < n; ++i) wa[i] += wb[r];
    kernel(a.data(), a.data(), 0, n, 1, b.data(), b.data(), 0, n, 1, n);
    if (rank == 0) for (int64_t i = 0; i < n; ++i) if (std::fabs(a[i] - wa[i]) > 1e-4f) bad = 1;
  }
  {
    std::vector<float> a(n), wa(n);
    for (int64_t i = 0; i < n; ++i) a[i] = wa[i] = float(i + 1);
    for (int64_t r = 0; r < n; ++r)
      for (int64_t i = 0; i < n; ++i) wa[i] += wa[r];
    kernel(a.data(), a.data(), 0, n, 1, a.data(), a.data(), 0, n, 1, n);
    for (int64_t i = 0; i < n; ++i) if (std::fabs(a[i] - wa[i]) > 1e-4f) bad = 1;
  }
  {
    std::vector<float> buf(n + 2), wbuf(n + 2);
    for (int64_t i = 0; i < n + 2; ++i) buf[i] = wbuf[i] = float(i + 1);
    for (int64_t r = 0; r < n; ++r)
      for (int64_t i = 0; i < n; ++i) wbuf[i] += wbuf[r + 2];
    kernel(buf.data(), buf.data(), 0, n, 1, buf.data() + 2, buf.data() + 2, 0, n, 1, n);
    for (int64_t i = 0; i < n + 2; ++i) if (std::fabs(buf[i] - wbuf[i]) > 1e-4f) bad = 1;
  }
  {
    std::vector<float> buf(2 * n), wbuf(2 * n);
    for (int64_t i = 0; i < 2 * n; ++i) buf[i] = wbuf[i] = float(i + 1);
    float *bptr = (rank == 0) ? buf.data() : (buf.data() + n);
    float *wbptr = (rank == 0) ? wbuf.data() : (wbuf.data() + n);
    for (int64_t r = 0; r < n; ++r)
      for (int64_t i = 0; i < n; ++i) wbuf[i] += wbptr[r];
    kernel(buf.data(), buf.data(), 0, n, 1, bptr, bptr, 0, n, 1, n);
    for (int64_t i = 0; i < n; ++i) if (std::fabs(buf[i] - wbuf[i]) > 1e-4f) bad = 1;
  }
  if (rank == 0) printf("alias_guard_native bad=%d\n", bad);
  MPI_Finalize();
  return bad ? 1 : 0;
}
""",
        (2,),
    ),
}

_STAGE7_CONVERGE_SCC_MLIR = """module {
  func.func @f(%a: memref<?xf32>, %b: memref<?xf32>, %c: memref<?xf32>,
               %d: memref<?xf32>, %n: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %z = arith.constant 0.0 : f32
    affine.for %t = 1 to %n {
      %prev = affine.load %d[%t - 1] : memref<?xf32>
      affine.store %prev, %d[%t] : memref<?xf32>
      affine.for %i = 0 to %n {
        %x = affine.load %b[%i] : memref<?xf32>
        affine.store %x, %a[%i] : memref<?xf32>
      }
      %s = scf.for %j = %c0 to %n step %c1 iter_args(%acc = %z) -> (f32) {
        %v = memref.load %c[%j] : memref<?xf32>
        memref.store %v, %a[%j] : memref<?xf32>
        %na = arith.addf %acc, %v : f32
        scf.yield %na : f32
      }
      memref.store %s, %c[%c0] : memref<?xf32>
    }
    return
  }
}
"""


def stage7(ctx):
    out = ctx.stage_dir("stage7")
    summary = {"structural": {}, "native": []}

    p_path = out / "converge_scc_ordering.mlir"
    p_path.write_text(_STAGE7_CONVERGE_SCC_MLIR)
    ctx.run(out, "converge_scc_ordering",
            [ctx.dhir_opt, p_path, ctx.config(2), "--affine-to-dhir"])
    summary["structural"]["converge_scc_ordering"] = "pass"
    print("PASS [stage7]: converge_scc_ordering", flush=True)

    if not ctx.args.skip_native:
        for name, (mlir_src, cc_src, ranks) in _STAGE7_CASES.items():
            cc_path = out / f"{name}_main.cc"
            cc_path.write_text(cc_src)
            for p in ranks:
                label = f"{name}_p{p}"
                lowered, obj = ctx.lower_to_obj(out, label, mlir_src, p)
                exe = ctx.link_exe(out, label, cc_path, obj)
                res = ctx.run_mpi(out, f"{label}_run", exe, p, 2, check=False)
                if res.returncode != 0:
                    detail = res.stdout.strip().replace("\n", " | ")
                    raise RuntimeError(f"{name} P={p} (rc={res.returncode}): {detail}")
                tag = ""
                if name == "scc_i1_index_crossing":
                    exercised = "[scc-distribute]" in lowered.stderr
                    assert exercised, f"{name} P={p}: did not exercise SCC split"
                    tag = " [scc=True]"
                elif name == "select_minmax_scf":
                    fired = "Exact integer reduction loop is independent" in lowered.stderr
                    guarded = "[scf-guard]" in lowered.stderr
                    assert fired, f"{name} P={p}: did not fire exact integer reduction loop"
                    tag = f" [int-red={fired} guard={guarded}]"
                summary["native"].append({"kernel": name, "ranks": p, "output": res.stdout.strip()})
                print(f"PASS [stage7]: {name} P={p}{tag}: {res.stdout.strip()}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Stage 8: depGraph MayAlias guards and fail-closed checks
# ---------------------------------------------------------------------------

_STAGE8_GUARD_MSG = "[depGraph] emitted rank-agreed alias guard"
_STAGE8_HARD_DEP_MSG = "Dependency (memory): Task "

_STAGE8_MAYALIAS_MLIR = """module {
  func.func @f(%a: memref<8xi32>, %b: memref<8xi32>) {
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %c1 = arith.constant 1 : index
    %c42 = arith.constant 42 : i32
    scf.for %i = %c0 to %c8 step %c1 {
      memref.store %c42, %a[%i] : memref<8xi32>
    }
    scf.for %i = %c2 to %c8 step %c1 {
      %v = memref.load %b[%i] : memref<8xi32>
      %w = arith.addi %v, %c42 : i32
      memref.store %w, %b[%i] : memref<8xi32>
    }
    return
  }
}
"""

_STAGE8_MAYALIAS_CC = r"""
#include <mpi.h>
#include <cstdint>
#include <cstdio>

extern "C" void f(int32_t*, int32_t*, int64_t, int64_t, int64_t,
                  int32_t*, int32_t*, int64_t, int64_t, int64_t);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  int bad = 0;
  {
    int32_t ref[8] = {0}, buf[8] = {0};
    for (int i = 0; i < 8; ++i) ref[i] = 42;
    for (int i = 2; i < 8; ++i) ref[i] += 42;
    f(buf, buf, 0, 8, 1, buf, buf, 0, 8, 1);
    if (rank == 0) {
      for (int i = 0; i < 8; ++i) {
        if (buf[i] != ref[i]) {
          printf("aliased mismatch got=[%d,%d,%d,%d,%d,%d,%d,%d]\n",
                 buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7]);
          bad = 1;
          break;
        }
      }
    }
  }
  {
    int32_t a[8] = {0}, b[8], wa[8], wb[8];
    for (int i = 0; i < 8; ++i) {
      b[i] = wb[i] = 10 + i;
      wa[i] = 42;
    }
    for (int i = 2; i < 8; ++i) wb[i] += 42;
    f(a, a, 0, 8, 1, b, b, 0, 8, 1);
    if (rank == 0) {
      for (int i = 0; i < 8; ++i) {
        if (a[i] != wa[i] || b[i] != wb[i]) {
          printf("disjoint mismatch at %d: a=%d(want %d) b=%d(want %d)\n",
                 i, a[i], wa[i], b[i], wb[i]);
          bad = 1;
          break;
        }
      }
    }
  }
  {
    int32_t buf[10], ref[10];
    for (int i = 0; i < 10; ++i) buf[i] = ref[i] = i;
    for (int i = 0; i < 8; ++i) ref[i] = 42;
    for (int i = 2; i < 8; ++i) ref[i + 2] += 42;
    f(buf, buf, 0, 8, 1, buf + 2, buf + 2, 0, 8, 1);
    if (rank == 0) {
      for (int i = 0; i < 10; ++i) {
        if (buf[i] != ref[i]) {
          printf("partial-overlap mismatch at %d: got=%d want=%d\n",
                 i, buf[i], ref[i]);
          bad = 1;
          break;
        }
      }
    }
  }
  if (rank == 0) printf("depgraph_mayalias_native bad=%d\n", bad);
  MPI_Finalize();
  return bad ? 1 : 0;
}
"""

_STAGE8_POLY_MVT_CC = r"""
#include <mpi.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

extern "C" void kernel_mvt(int32_t,
                           float*, float*, int64_t, int64_t, int64_t,
                           float*, float*, int64_t, int64_t, int64_t,
                           float*, float*, int64_t, int64_t, int64_t,
                           float*, float*, int64_t, int64_t, int64_t,
                           float*, float*, int64_t, int64_t, int64_t, int64_t, int64_t);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const int64_t m = MVT_ROWS, n = MVT_COLS;
  std::vector<float> y1(n), y2(m), A(m * n);
  for (int64_t j = 0; j < n; ++j)
    y1[j] = float((j % 7) + 1) * 0.25f;
  for (int64_t i = 0; i < m; ++i) {
    y2[i] = float((i % 5) + 1) * 0.5f;
    for (int64_t j = 0; j < n; ++j)
      A[i * n + j] = float(((i + j) % 11) - 5) * 0.01f;
  }
  int bad = 0;
  for (bool alias : {false, true}) {
    // The second view aliases the first n elements in the overlap case.
    std::vector<float> x1(m), x2(n), wx1(m), wx2(n);
    for (int64_t i = 0; i < m; ++i)
      x1[i] = wx1[i] = float(i % 13) * 0.1f;
    for (int64_t j = 0; j < n; ++j)
      x2[j] = wx2[j] = float((j + 3) % 13) * 0.1f;
    float *second = alias ? x1.data() : x2.data();
    float *expected = alias ? wx1.data() : wx2.data();
    auto initial = x1;
    for (int64_t i = 0; i < m; ++i)
      for (int64_t j = 0; j < n; ++j)
        wx1[i] += A[i * n + j] * y1[j];
    for (int64_t j = 0; j < n; ++j)
      for (int64_t i = 0; i < m; ++i)
        expected[j] += A[i * n + j] * y2[i];
    kernel_mvt(n,
               x1.data(), x1.data(), 0, m, 1,
               second, second, 0, n, 1,
               y1.data(), y1.data(), 0, n, 1,
               y2.data(), y2.data(), 0, m, 1,
               A.data(), A.data(), 0, m, n, n, 1);
    if (rank && !alias) {
      int changed = 0;
      for (int64_t i = 0; i < m; ++i)
        changed += initial[i] != x1[i];
      if (!changed || changed == m || initial.front() != x1.front())
        bad = 1;
    }
    if (rank == 0) {
      for (int64_t i = 0; i < m; ++i)
        if (!(std::fabs(x1[i] - wx1[i]) <= 1e-2f) ||
            (i < n && !(std::fabs(second[i] - expected[i]) <= 1e-2f))) {
          printf("mvt %s mismatch at %ld\n", alias ? "aliased" : "disjoint", (long)i);
          bad = 1;
          break;
        }
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (rank == 0) printf("poly_mvt_native bad=%d\n", bad);
  MPI_Finalize();
  return bad ? 1 : 0;
}
"""

_STAGE8_SPOOFED_GUARD_MLIR = """module {
  func.func @spoof(%a: memref<8xi32>, %b: memref<8xi32>) {
    %true = arith.constant true
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %c1 = arith.constant 1 : index
    %c42 = arith.constant 42 : i32
    scf.if %true {
      scf.for %i = %c0 to %c8 step %c1 {
        memref.store %c42, %a[%i] : memref<8xi32>
      }
      scf.for %i = %c2 to %c8 step %c1 {
        %v = memref.load %b[%i] : memref<8xi32>
        %w = arith.addi %v, %c42 : i32
        memref.store %w, %b[%i] : memref<8xi32>
      }
    } {dhir.rankAgreedGuard}
    return
  }
}
"""

_STAGE8_I128_GUARD_MLIR = """module {
  func.func @i128_guard(%a: memref<8xi32>, %b: memref<8xi32>) {
    %z = arith.constant 0 : i128
    %o = arith.constant 1 : i128
    %cond = arith.cmpi ne, %o, %z : i128
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %c1 = arith.constant 1 : index
    %c42 = arith.constant 42 : i32
    scf.if %cond {
      scf.for %i = %c0 to %c8 step %c1 {
        memref.store %c42, %a[%i] : memref<8xi32>
      }
      scf.for %i = %c2 to %c8 step %c1 {
        %v = memref.load %b[%i] : memref<8xi32>
        %w = arith.addi %v, %c42 : i32
        memref.store %w, %b[%i] : memref<8xi32>
      }
    } {dhir.rankAgreedGuard}
    return
  }
}
"""


def stage8(ctx):
    out = ctx.stage_dir("stage8")
    summary = {"structural": {}, "native": []}
    cfg2 = ctx.config(2)

    # Source selection can discharge MayAlias before graph construction.
    # Verify the operands and both arms, then exercise graph planning on the
    # very same tasks with the entry guard removed from the checkpoint.
    src = out / "mayalias.mlir"
    src.write_text(_STAGE8_MAYALIAS_MLIR)
    for p in (4, 2):
        label = f"entry_p{p}"
        checkpoint = ctx.run(out, label, [ctx.dhir_opt, src, ctx.config(p),
                                         "--local-workshare=false", *LOCAL_FLAGS]).stdout
        match = re.search(r'^    "dhir.if_disjoint"\(%arg0, %arg1\) \(\{\n'
                          r'(.*?)^      "dhir.yield"\(\) : \(\) -> \(\)\n    \}, \{\n'
                          r'(.*?)^    \}\) : [^\n]*\n', checkpoint, re.M | re.S)
        assert match and match[1].count('"dhir.task"') == 2 * p
        assert '"dhir.task"' not in match[2] and match[2].count("memref.store") == 2
        mid = ctx.run(out, label + "_vote", [ctx.dhir_opt, src, ctx.config(p), *MID_FLAGS]).stdout
        arm = fast_arm(mid)
        assert mid.count("mpi.allreduce(") == 1 and arm.count("mpi.send(") == 2 * (p - 1)
        summary["structural"][label] = {"entry_votes": 1, "tasks": 2 * p}
        if p == 2:
            task_ir = checkpoint[:match.start()] + match[1] + checkpoint[match.end():]

    direct = out / "direct_mayalias.mlir"
    direct.write_text(task_ir)
    res = ctx.run(out, "direct_mayalias", [ctx.dhir_opt, direct, cfg2,
                                          "--dhir-to-mpi", "--print-ownership"])
    assert _STAGE8_GUARD_MSG in res.stderr and "mpi.allreduce(" in res.stdout
    summary["structural"]["direct_mayalias"] = {"depgraph_guards": res.stderr.count(_STAGE8_GUARD_MSG)}

    if not ctx.args.skip_native:
        mvt_root = ROOT / "tests/polybench" if ctx.args.small_mvt else SUITES["polybench"]
        mvt = mvt_root / "mvt.mlir"
        _, bounds, shapes = parse_mlir(mvt)
        rows, cols = bounds[0][1], bounds[1][1]
        assert rows >= cols > 0 and bounds == [(0, rows), (0, cols), (0, cols), (0, rows)]
        assert shapes[-1] == [None, cols]
        summary["mvt"] = {"input": str(mvt.relative_to(ROOT)), "rows": rows, "cols": cols}
        tasks = ctx.run(out, "mvt_tasks", [ctx.dhir_opt, mvt, cfg2, *LOCAL_FLAGS]).stdout
        pairs = re.search(r'"dhir.if_disjoint"\(([^)]+)\)', tasks).group(1).split(", ")
        assert ("%arg1", "%arg2") in zip(pairs[::2], pairs[1::2])
        assert tasks.split("\n    }, {", 1)[0].count('"dhir.task"') == 4
        mid = ctx.run(out, "mvt_vote", [ctx.dhir_opt, mvt, cfg2, *MID_FLAGS]).stdout
        assert re.search(r"mpi.allreduce\(%\w+, (%\w+), MPI_MIN, .*\n"
                         r"\s*(%\w+) = memref.load \1\[.*\n\s*%\w+ = arith.constant 0 : i32\n"
                         r"\s*(%\w+) = arith.cmpi ne, \2, .*\n\s*scf.if \3 \{", mid)
        arm = fast_arm(mid)
        assert arm.count("call @dhir_comm_gather(") == 2
        assert mid.count("call @dhir_comm_gather(") == 2
        assert "call @dhir_comm_" not in mid[:mid.index("mpi.allreduce(")]
        mvt_driver = f"#define MVT_ROWS {rows}\n#define MVT_COLS {cols}\n" + _STAGE8_POLY_MVT_CC
        native_cases = [
            ("depgraph_mayalias_native", _STAGE8_MAYALIAS_MLIR, _STAGE8_MAYALIAS_CC, (1, 2, 4), (2, 4)),
            ("poly_mvt_native", mvt.read_text(), mvt_driver, (2, 4), ()),
        ]
        for name, mlir_src, cc_src, ranks, expect_guard_ranks in native_cases:
            cc_path = out / f"{name}_main.cc"
            cc_path.write_text(cc_src)
            for p in ranks:
                label = f"{name}_p{p}"
                lowered, obj = ctx.lower_to_obj(out, label, mlir_src, p, extra_flags=("--print-ownership",))
                exe = ctx.link_exe(out, label, cc_path, obj)
                run_res = ctx.run_mpi(out, f"{label}_run", exe, p, 2, check=False)
                dg = lowered.stderr.count(_STAGE8_GUARD_MSG)
                if p in expect_guard_ranks:
                    guarded = re.findall(r"\[transfer\] .*?version=(\d+) out=0 guards=1 ", lowered.stderr)
                    assert sorted(guarded) == ["1"] * p + ["2"] * p and dg == 0, (name, p, guarded, dg)
                if run_res.returncode != 0:
                    detail = run_res.stdout.strip().replace("\n", " | ")
                    raise RuntimeError(f"{name} P={p} (rc={run_res.returncode}): {detail}")
                summary["native"].append({"kernel": name, "ranks": p, "guards": dg, "output": run_res.stdout.strip()})
                print(f"PASS [stage8]: {name} P={p} [dg={dg}]: {run_res.stdout.strip()}", flush=True)

    for name, mlir_src in [
        ("spoofed_rank_agreed_guard", _STAGE8_SPOOFED_GUARD_MLIR),
        ("i128_guard", _STAGE8_I128_GUARD_MLIR),
    ]:
        p = out / f"{name}.mlir"
        p.write_text(mlir_src)
        res = ctx.run(out, name, [ctx.dhir_opt, p, cfg2, *MID_FLAGS, "--print-ownership"], check=False)
        dg = res.stderr.count(_STAGE8_GUARD_MSG)
        if res.returncode != 0 or dg < 1:
            raise RuntimeError(f"{name}: expected rc=0 and depGraph guard >= 1, got rc={res.returncode} dg={dg}")
        summary["structural"][name] = {"depgraph_guards": dg}
        print(f"PASS [stage8]: {name} [rc=0 dg={dg}]", flush=True)

    if "%subview =" not in task_ir:
        raise RuntimeError("direct_dhir_reinterpret_cast: expected %subview in lowered task IR")
    patched = (
        task_ir.replace(
            "%subview = memref.subview %arg0",
            "%rc_base = memref.reinterpret_cast %arg0 to offset: [4], sizes: [8], strides: [1] "
            ": memref<8xi32> to memref<8xi32, strided<[1], offset: 4>>\n"
            "    %subview = memref.subview %rc_base",
            1,
        )
        .replace(
            "memref<8xi32> to memref<4xi32, strided<[1]>>",
            "memref<8xi32, strided<[1], offset: 4>> to memref<4xi32, strided<[1], offset: 4>>",
            1,
        )
        .replace(
            "memref<4xi32, strided<[1]>>",
            "memref<4xi32, strided<[1], offset: 4>>",
        )
    )
    if "memref.reinterpret_cast" not in patched:
        raise RuntimeError("direct_dhir_reinterpret_cast: failed to inject reinterpret_cast")
    patched_path = out / "reinterpret_patched.mlir"
    patched_path.write_text(patched)
    res = ctx.run(out, "reinterpret_step2", [ctx.dhir_opt, patched_path, cfg2, "--dhir-to-mpi", "--debug-depgraph"], check=False)
    if res.returncode <= 0 or "region mismatch" not in res.stderr:
        raise RuntimeError("inconsistent reinterpret_cast slice was not rejected by the verifier")
    summary["structural"]["wrong_view_origin"] = {"rejected": True}

    # A consistent logical destination still needs hard graph edges. Use
    # both slices of an in-bounds reinterpretation. A span of the original
    # descriptor cannot in general prove disjointness for a reinterpret_cast.
    before, sep, body = task_ir.partition("    %subview =")
    if not sep or body.count("%arg0") != 4:
        raise RuntimeError("unexpected view and actualBuffer use count")
    consistent = (before + "    %rc_base = memref.reinterpret_cast %arg0 to "
                  "offset: [0], sizes: [8], strides: [1] : memref<8xi32> to memref<8xi32>\n"
                  + sep + body.replace("%arg0", "%rc_base"))
    hard_path = out / "reinterpret_consistent.mlir"
    hard_path.write_text(consistent)
    res = ctx.run(out, "reinterpret_hard", [ctx.dhir_opt, hard_path, cfg2, "--dhir-to-mpi",
                                            "--debug-depgraph", "--print-ownership"], check=False)
    dg = res.stderr.count(_STAGE8_GUARD_MSG)
    hard_dep = res.stderr.count(_STAGE8_HARD_DEP_MSG)
    if res.returncode != 0 or dg != 0 or hard_dep < 2:
        raise RuntimeError(
            f"direct_dhir_reinterpret_cast: expected rc=0 dg=0 hard_dep>=2, "
            f"got rc={res.returncode} dg={dg} hard_dep={hard_dep}"
        )
    summary["structural"]["direct_dhir_reinterpret_cast"] = {"depgraph_guards": dg, "hard_deps": hard_dep}
    print(f"PASS [stage8]: direct_dhir_reinterpret_cast [rc=0 dg={dg} hard_dep={hard_dep}]", flush=True)
    return summary


# ---------------------------------------------------------------------------
# CLI and stage registry
# ---------------------------------------------------------------------------

STAGES = {
    1: ("Shared range proofs, affine bands, and shard ownership retention", stage1),
    2: ("Dependence-driven fission and local histogram scheduling", stage2),
    3: ("Buffer demand and dataflow ownership plan", stage3),
    4: ("Exact integer reduction descriptors", stage4),
    5: ("Shared slabs, forward validity, and multi-field halos", stage5),
    6: ("Shared scalar access summaries and local worksharing", stage6),
    7: ("SCC distribution, integer select min/max, and alias guard edge cases", stage7),
    8: ("depGraph MayAlias guards and fail-closed checks", stage8),
}


def parse_stages(spec):
    if spec.strip().lower() == "all":
        return list(STAGES)
    selected = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-", 1))
            if lo > hi:
                raise ValueError(f"Invalid stage range: {part}")
            nums = range(lo, hi + 1)
        else:
            nums = (int(part),)
        for n in nums:
            if n not in STAGES:
                raise ValueError(f"Unknown stage {n}; valid stages are {min(STAGES)}-{max(STAGES)}")
            if n not in selected:
                selected.append(n)
    if not selected:
        raise ValueError("No stages selected")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stages", default="all",
                        help="stages to run: 'all' or comma-separated numbers/ranges (e.g. '1,3-5,8')")
    parser.add_argument("--list", action="store_true", help="list available stages and exit")
    parser.add_argument("--dhir-opt", type=Path, default=Path(os.environ.get("DHIR_OPT", BUILD / "bin/dhir-opt")))
    parser.add_argument("--llvm-bin", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--corpus", action="store_true",
                        help="also run 54-kernel corpus checks for selected stages 1-6")
    parser.add_argument("--skip-native", action="store_true", help="skip MPI/OpenMP native executions")
    parser.add_argument("--small-mvt", action="store_true",
                        help="stage 8: use the small rectangular CI fixture for native MVT")
    parser.add_argument("--tpacf-only", action="store_true", help="stage 4: run tpacf native check instead of synthetic")
    parser.add_argument("--measure-only", action="store_true", help="stage 5: run only the baseline traffic probe")
    parser.add_argument("--guards-only", action="store_true", help="stage 6: run only layout/alias guard checks")
    args = parser.parse_args()

    if args.list:
        for num, (desc, _) in STAGES.items():
            print(f"  {num}: {desc}")
        return

    if args.measure_only and (args.skip_native or args.corpus or parse_stages(args.stages) != [5]):
        parser.error("--measure-only requires --stages 5 and native execution without --corpus")
    if not __debug__:
        parser.error("legality tests require Python assertions")
    args.dhir_opt = args.dhir_opt.resolve()
    if args.llvm_bin:
        args.llvm_bin = args.llvm_bin.resolve()
    selected = parse_stages(args.stages)
    out = Path(tempfile.mkdtemp(prefix="dhir-legality-tests-", dir=os.environ.get("DHIR_TEST_OUTPUT")))
    print(f"Artifacts: {out}", flush=True)
    print(f"Stages: {selected}", flush=True)

    ctx = Context(args=args, out=out)
    summary = {
        "compiler_sha256": hashlib.sha256(args.dhir_opt.read_bytes()).hexdigest(),
        "selected_stages": selected,
        "mpi_impl": ctx.abi,
        "runtime": str(ctx.runtime),
        "runtime_sha256": hashlib.sha256(ctx.runtime.read_bytes()).hexdigest(),
        "stages": {},
        "failed_stages": [],
    }
    if args.baseline:
        summary["baseline_sha256"] = hashlib.sha256(args.baseline.read_bytes()).hexdigest()

    for num in selected:
        desc, fn = STAGES[num]
        print(f"\n=== Stage {num}: {desc} ===", flush=True)
        try:
            result = fn(ctx)
            if not (args.skip_native or args.guards_only or args.measure_only):
                expected = [6, 27, 54, 9 if args.tpacf_only else 12, 37, 51, 13, 5][num - 1]
                assert len(result["native"]) == expected, f"expected {expected} native launches"
            if args.corpus and num <= 6:
                expected = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                            for _, path in verified_corpus()}
                rows = result["corpus"]
                assert len(rows) == len(expected) == 54
                assert {r["input"]: r.get("sha256", r.get("source_sha256")) for r in rows} == expected
            summary["stages"][f"stage{num}"] = {"status": "pass", **result}
            print(f"STAGE {num}: PASS", flush=True)
        except Exception as exc:
            summary["failed_stages"].append(num)
            summary["stages"][f"stage{num}"] = {
                "status": "fail",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
            print(f"STAGE {num}: FAIL: {exc}", flush=True)

    summary_path = out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSummary: {summary_path}", flush=True)
    if summary["failed_stages"]:
        print(f"FAILED stages: {summary['failed_stages']}", flush=True)
        raise SystemExit(1)
    print(f"ALL {len(selected)} selected stage(s) PASSED", flush=True)


if __name__ == "__main__":
    main()
