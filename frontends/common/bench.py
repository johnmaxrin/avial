#!/usr/bin/env python3
"""Time models compiled by DHIR and write per-rank MPI tables.

  bench.py --models mlp,resnet18 --np 1,2,4 --threads 1,2 --iters 10 --warmup 2 \\
           --work DIR --out RESULTS
  bench.py --from-manifest --bench-only [--frontend FE] [--tier N] [--local-only] [--filter REGEX] ...

For each model: export it once (frontends/<frontend>/export.py into the model
cache, as the tests do, with the interpreter its frontend.toml names), generate
a benchmark driver (emit_driver.py --bench),
then for each rank count compile it once with the PMPI profiler
(tests/tools/build_and_run_mpi.sh --profile --build-only, with that count's
tests/configs/system_config_<N>_cpu.json), and run it under mpirun once per
thread count (OMP_NUM_THREADS). Every run checks the first call's results.
DHIR_MPIRUN_FLAGS, if set, is passed to mpirun ahead of the binding flags.

RESULTS gets, per run, <model>_<frontend>_np<N>_t<T>.{md,csv,log}: the per-rank
table in the paper's column order (MPI counts and times are totals over the
timed calls) and the raw output; and summary.{md,csv}: per model, ranks x
threads -> per-call time (the slowest rank's mean), first call, speedup over
1 rank x 1 thread, MPI's share of the time, plus the environment.

Ranks are bound when ranks x threads fit the physical cores (else the
hardware threads); otherwise the run is oversubscribed and unbound, and the
summary says so. All ranks run on this host.

--from-manifest takes the models from the frontends' manifests (manifest.py), with
--bench-only those they mark for timing, and their rank counts unless --np is
given. It exports to <cache>/<frontend>/<model>, as the tests generated from the
manifests do, and also writes RESULTS/summary.json, one table per run.

Kernels are compiled with --kernel-opt, else $DHIR_KERNEL_OPT, else the default of
tests/tools/env.sh. Idle OpenMP threads spin (OMP_WAIT_POLICY=active) when ranks x
threads fit the CPUs this process may use, and sleep (passive) when they do not,
unless OMP_WAIT_POLICY is set. DHIR_TASK_PARALLEL_MIN_WORK, if set, is the least work of a loop
nest that runs on several threads (dhir-opt's --task-parallel-min-work), and
DHIR_DISTRIBUTE_MIN_WORK the work that takes as long as one message between the ranks
(--distribute-min-work). The summary names all four.
"""
import argparse
import csv
import datetime
import io
import json
import os
import pathlib
import platform
import re
import shlex
import subprocess
import sys

import manifest  # same directory; standard library only
from conformance import REPO, RUN_MPI, first_reason, run

HERE = pathlib.Path(__file__).resolve().parent

# Per-rank columns, in the paper's order, and the matching CSV fields.
TABLE_HEADER = ("| Rank | Node | Type | MPI Send (freq, ms) | MPI Recv (freq, ms) | "
                "MPI Barrier (freq, ms) | Other MPI (freq, ms) | MPI Total (ms) | "
                "Bytes sent/recv | GPU memcpy (freq, ms) | GPU sync (ms) | Wall (ms) | "
                "Per call (ms) |")
RANK_FIELDS = ["rank", "node", "type", "send_n", "send_ms", "recv_n", "recv_ms", "barrier_n",
               "barrier_ms", "other_n", "other_ms", "mpi_ms", "bytes_sent", "bytes_recv",
               "gpu_memcpy_n", "gpu_memcpy_ms", "gpu_sync_ms", "wall_ms", "first_ms", "mean_ms",
               "min_ms", "max_ms"]
SUMMARY_FIELDS = ["model", "frontend", "ranks", "threads", "status", "per_call_ms",
                  "first_call_ms", "speedup", "mpi_share", "binding", "wait_policy", "batch", "notes"]
OMP_ENV = ("OMP_WAIT_POLICY", "OMP_PROC_BIND", "OMP_PLACES", "KMP_BLOCKTIME", "KMP_AFFINITY")
# The driver prints PASS or FAIL on a line of its own once every rank has checked.
PASS_LINE = re.compile(r"^PASS\r?$", re.MULTILINE)


def csv_list(text, what):
    try:
        values = [int(x) for x in text.split(",") if x.strip()]
    except ValueError:
        values = []
    if not values or any(v <= 0 for v in values):
        sys.exit(f"bench.py: error: --{what} {text!r} is not a list of positive integers")
    return values


def key_values(line):
    """{'rank': '0', ...} from 'DHIR_PROF,rank=0,...'."""
    return dict(f.split("=", 1) for f in line.strip().split(",")[1:] if "=" in f)


def parse_output(text):
    prof, bench, top = {}, {}, {}
    for line in text.splitlines():
        if line.startswith("DHIR_PROF,"):
            kv = key_values(line)
            prof[int(kv["rank"])] = kv
        elif line.startswith("DHIR_BENCH,"):
            kv = key_values(line)
            bench[int(kv["rank"])] = kv
        elif line.startswith("DHIR_BENCH_MAX,"):
            top = key_values(line)
    return prof, bench, top


# --- environment -------------------------------------------------------------

def command_output(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def usable_cpus():
    """The CPUs this process may run on (taskset, cgroup cpusets, docker --cpuset-cpus, Slurm), or None where the
    platform cannot tell."""
    try:
        return os.sched_getaffinity(0)
    except (AttributeError, OSError):
        return None


def cpu_info():
    """(model name, physical cores, hardware threads) of the CPUs this process may run on, not of the whole host.
    Without core ids in /proc/cpuinfo (most ARM hosts), the cores are counted as hardware threads."""
    usable = usable_cpus()
    model, cores = "unknown", set()
    try:
        proc = phys = core = None

        def end_processor():
            if core is not None and (usable is None or proc in usable):
                cores.add((phys, core))

        for line in open("/proc/cpuinfo"):
            k, _, v = line.partition(":")
            k, v = k.strip(), v.strip()
            if k == "processor":
                proc = int(v) if v.isdigit() else None
            elif k == "model name":
                model = v
            elif k == "physical id":
                phys = v
            elif k == "core id":
                core = v
            elif not k:  # a blank line ends a processor
                end_processor()
                proc = phys = core = None
        end_processor()
    except OSError:
        pass
    threads = len(usable) if usable else (os.cpu_count() or 1)
    return model, len(cores) or threads, threads


def cpu_list(cpus):
    """'0-3,8' for {0, 1, 2, 3, 8}."""
    ranges, cpus = [], sorted(cpus)
    for c in cpus:
        if ranges and c == ranges[-1][1] + 1:
            ranges[-1][1] = c
        else:
            ranges.append([c, c])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in ranges)


def mpi_info():
    impl = os.environ.get("DHIR_MPI_IMPL") or command_output(
        ["bash", str(REPO / "tests" / "tools" / "mpi_impl.sh")]) or "openmpi"
    mpirun = os.environ.get("MPIRUN", "mpirun")
    lines = [l for l in command_output([mpirun, "--version"]).splitlines() if l.strip()]
    return impl, mpirun, lines[0] if lines else "unknown"


def git_sha():
    """The checkout's short commit, with -dirty if a tracked file has changed; "unknown" outside a git work tree
    (a source tarball, the Colab bundle) or without git."""
    sha = command_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"])
    if not sha:
        return "unknown"
    changed = command_output(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"])
    return sha + ("-dirty" if changed else "")


def binding(impl, ranks, threads, cores, hwthreads, mode):
    """(mpirun flags, description, oversubscribed?)."""
    if mode == "auto" and ranks * threads <= cores:
        if impl == "openmpi":
            return ["--map-by", f"slot:PE={threads}", "--bind-to", "core"], \
                f"{threads} core(s)/rank", False
        return ["-bind-to", f"core:{threads}"], f"{threads} core(s)/rank", False
    if mode == "auto" and ranks * threads <= hwthreads:
        if impl == "openmpi":
            return ["--use-hwthread-cpus", "--map-by", f"slot:PE={threads}", "--bind-to",
                    "hwthread"], f"{threads} hw thread(s)/rank (SMT)", False
        return ["-bind-to", f"hwthread:{threads}"], f"{threads} hw thread(s)/rank (SMT)", False
    over = ranks * threads > hwthreads
    flags = ["--oversubscribe", "--bind-to", "none"] if impl == "openmpi" else ["-bind-to", "none"]
    return flags, "unbound" + (", oversubscribed" if over else ""), over


def wait_policy(ranks, threads, cpus, env):
    """OMP_WAIT_POLICY for a run: env's, if it has one; else active when every thread can have a CPU of its own, so that
    a parallel region does not wait for sleeping threads to wake up, and passive when threads share CPUs, where a
    spinning thread would take the CPU another one needs."""
    return env.get("OMP_WAIT_POLICY") or ("active" if ranks * threads <= cpus else "passive")


def kernel_flags(flag=None):
    """The compiler flags of the kernels: flag (--kernel-opt) if given, else what tests/tools/env.sh makes of
    $DHIR_KERNEL_OPT, which has the default."""
    if flag is not None:
        return flag
    return subprocess.run(["bash", "-c", 'source "$1" && printf %s "$DHIR_KERNEL_OPT"', "bench.py",
                           str(REPO / "tests" / "tools" / "env.sh")],
                          stdout=subprocess.PIPE, text=True, check=True, timeout=60).stdout


def cache_dir(frontend, model):
    """Where the model cache keeps an export: where the tests of tests/linalg/models look for those of the torch and
    onnx frontends, and <frontend>/<model>, as conformance.py has it, for the others."""
    return {"torch": model, "onnx": f"{model}_onnx"}.get(frontend, f"{frontend}/{model}")


# --- tables ------------------------------------------------------------------

def fnum(x, digits=3):
    try:
        return f"{float(x):.{digits}f}"
    except (TypeError, ValueError):
        return str(x)


def summary_row(model, frontend, np, t, status, batch="", per_call="", first="", share=None, bind="", notes="",
                policy=""):
    """One row of summary.csv. Times keep their full precision (the driver prints them to 0.1 us): bench_variance.py
    computes its statistics from them, and per-call times of small models are a few microseconds. Only the
    Markdown rounds them."""
    def full(x):
        return repr(float(x)) if isinstance(x, (int, float)) else str(x)

    return dict(model=model, frontend=frontend, ranks=np, threads=t, status=status, per_call_ms=full(per_call),
                first_call_ms=full(first), per_call_raw=per_call, speedup="",
                mpi_share="" if share is None else f"{share:.3f}", binding=bind, wait_policy=policy, batch=batch,
                notes=notes)


def rank_rows(prof, bench):
    rows = []
    for r in sorted(prof):
        p, b = prof[r], bench.get(r, {})
        rows.append({**{k: p.get(k, "") for k in RANK_FIELDS[:18]},
                     **{k: b.get(k, "") for k in RANK_FIELDS[18:]}, "rank": r})
    return rows


def gpu_memcpy(row):
    n, ms = row["gpu_memcpy_n"], row["gpu_memcpy_ms"]
    return "n/a" if n == "n/a" else f"{n}, {ms}"


def write_run_tables(path, title, note, rows):
    md = [f"# {title}", "", note, "", TABLE_HEADER, "|" + "---|" * 13]
    for r in rows:
        md.append(f"| {r['rank']} | {r['node']} | {r['type']} | {r['send_n']}, {r['send_ms']} | "
                  f"{r['recv_n']}, {r['recv_ms']} | {r['barrier_n']}, {r['barrier_ms']} | "
                  f"{r['other_n']}, {r['other_ms']} | {r['mpi_ms']} | "
                  f"{r['bytes_sent']} / {r['bytes_recv']} | {gpu_memcpy(r)} | "
                  f"{r['gpu_sync_ms']} | {r['wall_ms']} | {fnum(r['mean_ms'])} |")
    path.with_suffix(".md").write_text("\n".join(md) + "\n")
    with open(path.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, RANK_FIELDS)
        w.writeheader()
        w.writerows(rows)


def mpi_share(prof):
    shares = [float(p["mpi_ms"]) / float(p["wall_ms"]) for p in prof.values()
              if float(p.get("wall_ms", 0) or 0) > 0]
    return sum(shares) / len(shares) if shares else None


def min_work(env, variable):
    """What the summary says of a threshold that tests/tools/env.sh takes from `variable`."""
    if env.get("DHIR_PIPELINE"):
        return f"as in DHIR_PIPELINE ({env['DHIR_PIPELINE']})"
    if env.get(variable):
        return f"{env[variable]} ({variable})"
    return "dhir-opt's default"


def environment(args, sha, cpus, mpi, kernel_opt, env):
    """The lines of the summary's environment block. cpus: (model name, physical cores, hardware threads, the usable
    CPUs or None); mpi: (implementation, mpirun, version); kernel_opt: the kernels' compiler flags; env: the environment
    variables bench.py started with."""
    cpu_model, cores, hwthreads, usable = cpus
    impl, mpirun, mpi_version = mpi
    policy = "from the environment" if env.get("OMP_WAIT_POLICY") else \
        f"active where ranks x threads <= the {hwthreads} usable hardware threads, else passive"
    return [
        "## Environment", "",
        f"- date: {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}",
        f"- git: {sha}",
        f"- host: {platform.node()} ({platform.system()} {platform.release()}); all ranks "
        "on this host",
        f"- CPU: {cpu_model}; {cores} physical cores, {hwthreads} hardware threads usable "
        f"(affinity: {cpu_list(usable) if usable else 'unknown'}; the host has {os.cpu_count()} hardware threads)",
        f"- MPI: {impl}, {mpi_version} ({mpirun})",
        f"- kernel flags: {kernel_opt.strip() or 'none (unoptimized)'}",
        f"- task-parallel-min-work: {min_work(env, 'DHIR_TASK_PARALLEL_MIN_WORK')}",
        f"- distribute-min-work: {min_work(env, 'DHIR_DISTRIBUTE_MIN_WORK')}",
        f"- OpenMP threads per rank: {args.threads} (OMP_NUM_THREADS per run); environment: " +
        ", ".join(f"{k}={env.get(k, 'unset')}" for k in OMP_ENV),
        f"- OpenMP wait policy: {policy}; per run below",
        f"- binding: {args.bind} (auto: ranks x threads <= physical cores -> cores, else <= "
        "hardware threads -> hardware threads, else unbound; per run below)",
        f"- calls: first call timed alone, then {args.warmup} warm-up, then {args.iters} "
        "timed; per call = the slowest rank's mean; MPI share = mean over ranks of MPI "
        "time / wall time",
        "",
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", help="comma-separated model names (required without --from-manifest)")
    ap.add_argument("--frontend", help="directory under frontends/ (default: torch; with --from-manifest: all)")
    ap.add_argument("--np", help="comma-separated rank counts (default: 1,2,4; with --from-manifest: those of "
                    "each entry)")
    ap.add_argument("--threads", default="1", help="comma-separated OpenMP threads per rank")
    ap.add_argument("--iters", type=int, default=10, help="timed calls per run (default 10)")
    ap.add_argument("--warmup", type=int, default=2, help="untimed calls first (default 2)")
    ap.add_argument("--work", required=True, type=pathlib.Path, help="drivers and programs")
    ap.add_argument("--out", required=True, type=pathlib.Path, help="result tables")
    ap.add_argument("--cache", type=pathlib.Path,
                    default=pathlib.Path(os.environ.get(
                        "DHIR_MODEL_CACHE", os.path.expanduser("~/.cache/dhir-models"))),
                    help="exported models (default: $DHIR_MODEL_CACHE or ~/.cache/dhir-models)")
    ap.add_argument("--bind", choices=("auto", "none"), default="auto",
                    help="auto: bind ranks when they fit the cores (default); none: never")
    ap.add_argument("--kernel-opt", metavar="FLAGS",
                    help="compiler flags for the kernels, e.g. --kernel-opt=-O0 (with the '='; default: "
                    "$DHIR_KERNEL_OPT, else that of tests/tools/env.sh, -O2)")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per step")
    manifest.add_selection(ap)
    ap.add_argument("--bench-only", action="store_true",
                    help="with --from-manifest: only the models it marks with bench = true")
    args = ap.parse_args()
    runs = manifest.runs(ap, args, [1, 2, 4], args.bench_only)
    threads = csv_list(args.threads, "threads")
    if args.iters <= 0 or args.warmup < 0:
        sys.exit("bench.py: error: --iters must be positive and --warmup non-negative")
    for np in dict.fromkeys(np for r in runs for np in r.np):
        if not (REPO / "tests" / "configs" / f"system_config_{np}_cpu.json").is_file():
            sys.exit(f"bench.py: error: no tests/configs/system_config_{np}_cpu.json for --np {np}")
    args.out.mkdir(parents=True, exist_ok=True)

    sha = git_sha()  # now: the checkout may change while the runs take their time
    cpu_model, cores, hwthreads = cpu_info()
    usable = usable_cpus()
    impl, mpirun, mpi_version = mpi_info()
    try:
        kernel_opt = kernel_flags(args.kernel_opt)
    except (OSError, subprocess.SubprocessError) as e:
        sys.exit(f"bench.py: error: cannot read the kernel flags from tests/tools/env.sh: {e}")
    user_flags = shlex.split(os.environ.get("DHIR_MPIRUN_FLAGS", ""))
    summary, results, failed = [], [], False

    print("| model | frontend | ranks | threads | status | per call (ms) | binding |")
    print("|---|---|---|---|---|---|---|", flush=True)

    def record(model, np, t, status, batch="", per_call="", first="", share=None, bind="",
               notes="", policy="", seconds=0.0, reason="", log=""):
        nonlocal failed
        failed |= status != "PASS"
        notes = "; ".join(filter(None, (notes, reason)))
        summary.append(summary_row(model, frontend.name, np, t, status, batch, per_call, first, share, bind,
                                   notes, policy))
        results.append({"frontend": frontend.name, "model": model, "np": np, "threads": t, "status": status,
                        "diff": manifest.worst_diff(re.findall(r"max abs diff (\S+)", log)),
                        "seconds": round(seconds, 1), "reason": reason, "per_call_ms": per_call or None,
                        "first_call_ms": first or None})
        print(f"| {model} | {frontend.name} | {np} | {t} | {status} | {fnum(per_call)} | "
              f"{bind} |",
              flush=True)

    for frontend, python, model, nps, tolerances, _ in runs:
        export_dir = args.cache / (f"{frontend.name}/{model}" if args.from_manifest else cache_dir(frontend.name, model))
        print(f"bench.py: exporting {model} to {export_dir}", file=sys.stderr, flush=True)
        rc, log, secs = run([python, str(frontend.script), "--model", model, "--out", str(export_dir)], args.timeout)
        reason = first_reason(log)
        if rc == 0 and not (export_dir / f"{model}.json").is_file():
            rc, reason = 1, f"the exporter wrote no {model}.json"
        if rc != 0:
            for np in nps:
                for t in threads:
                    record(model, np, t, "EXPORT FAILED", seconds=secs, reason=reason)
            continue
        meta = json.loads((export_dir / f"{model}.json").read_text())
        batch = meta["inputs"][0]["shape"][0] if meta["inputs"][0]["shape"] else 1
        work = args.work / frontend.name / model
        work.mkdir(parents=True, exist_ok=True)
        driver = work / f"{model}_bench.c"
        rc, log, _ = run([sys.executable, str(HERE / "emit_driver.py"),
                          str(export_dir / f"{model}.mlir"), "--function", meta["function"],
                          "--bench", str(args.iters), "--warmup", str(args.warmup), *tolerances,
                          "-o", str(driver)], args.timeout)
        if rc != 0:
            for np in nps:
                for t in threads:
                    record(model, np, t, "DRIVER FAILED", batch, reason=first_reason(log))
            continue

        for np in nps:
            prog = work / f"np{np}" / "prog"
            prog.parent.mkdir(parents=True, exist_ok=True)
            print(f"bench.py: compiling {model} for {np} ranks", file=sys.stderr, flush=True)
            # On CPU nodes whatever DHIR_CONFIG_KIND says: bench.py launches the program itself, without the
            # GPU setup build_and_run_mpi.sh does for a cluster with GPU nodes.
            rc, log, secs = run(["bash", str(RUN_MPI), str(export_dir / f"{model}.mlir"),
                                 "--driver", str(driver), "--np", str(np), "--profile",
                                 "--build-only", str(prog)], args.timeout,
                                env={**os.environ, "DHIR_CONFIG_KIND": "cpu", "DHIR_KERNEL_OPT": kernel_opt})
            if rc != 0:
                for t in threads:
                    record(model, np, t, "COMPILE FAILED", batch, seconds=secs, reason=first_reason(log))
                continue
            for t in threads:
                flags, bind, over = binding(impl, np, t, cores, hwthreads, args.bind)
                policy = wait_policy(np, t, hwthreads, os.environ)
                omp = {"OMP_NUM_THREADS": str(t), "OMP_WAIT_POLICY": policy}
                env_flags = [f for k, v in omp.items()
                             for f in (("-x", k) if impl == "openmpi" else ("-genv", k, v))]
                rc, log, secs = run([mpirun, *user_flags, *flags, *env_flags, "-np", str(np),
                                     str(prog), str(export_dir / model)], args.timeout,
                                    env={**os.environ, **omp})
                name = args.out / f"{model}_{frontend.name}_np{np}_t{t}"
                name.with_suffix(".log").write_text(log)
                prof, bench, top = parse_output(log)
                notes = []
                if batch < np:
                    notes.append(f"batch {batch} < {np} ranks: some ranks idle")
                if over:
                    notes.append("oversubscribed")
                if rc != 0 or not PASS_LINE.search(log) or len(prof) != np or not top:
                    status = "TIMEOUT" if rc is None else "FAIL"
                    record(model, np, t, status, batch, bind=bind,
                           notes="; ".join(notes), policy=policy, seconds=secs, reason=first_reason(log), log=log)
                    continue
                rows = rank_rows(prof, bench)
                write_run_tables(
                    name, f"{model} ({frontend.name}): {np} rank(s) x {t} thread(s)",
                    f"{args.iters} timed calls after {args.warmup} warm-up calls. MPI "
                    "columns are totals over the timed calls; Wall is the time from the "
                    "profiler's reset to its report; Per call is the rank's mean. Binding: "
                    f"{bind}. OMP_WAIT_POLICY: {policy}. Kernel flags: {kernel_opt.strip() or 'none'}. One host.",
                    rows)
                record(model, np, t, "PASS", batch, float(top["mean_ms"]),
                       float(top["first_ms"]), mpi_share(prof), bind, "; ".join(notes), policy, secs, log=log)

    # Speedup over 1 rank x 1 thread of the same model, when that run is here.
    for row in summary:
        base = [r for r in summary if (r["frontend"], r["model"]) == (row["frontend"], row["model"]) and
                r["ranks"] == 1 and r["threads"] == 1 and r["status"] == "PASS"]
        if base and row["status"] == "PASS" and row["per_call_raw"] > 0:
            row["speedup"] = f"{base[0]['per_call_raw'] / row['per_call_raw']:.2f}"

    env = environment(args, sha, (cpu_model, cores, hwthreads, usable), (impl, mpirun, mpi_version), kernel_opt,
                      os.environ)
    md = ["# DHIR benchmark", ""] + env
    for fe, model in dict.fromkeys((r["frontend"], r["model"]) for r in summary):
        md += [f"## {model} ({fe})", "",
               "| ranks | threads | per call (ms, max over ranks) | first call (ms) | "
               "speedup vs 1x1 | MPI share | binding | wait policy | notes |", "|---" * 9 + "|"]
        for r in summary:
            if (r["frontend"], r["model"]) == (fe, model):
                per_call = fnum(r["per_call_ms"]) if r["status"] == "PASS" else r["status"]
                md.append(f"| {r['ranks']} | {r['threads']} | {per_call} | "
                          f"{fnum(r['first_call_ms'])} | {r['speedup'] or '-'} | "
                          f"{r['mpi_share'] or '-'} | {r['binding']} | {r['wait_policy'] or '-'} | {r['notes']} |")
        md.append("")
    (args.out / "summary.md").write_text("\n".join(md))
    buf = io.StringIO()
    w = csv.DictWriter(buf, SUMMARY_FIELDS, lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    w.writerows(summary)
    (args.out / "summary.csv").write_text(buf.getvalue())
    if args.from_manifest:
        manifest.write_json(args.out / "summary.json", results)
    sys.exit(1 if failed or not summary else 0)


if __name__ == "__main__":
    main()
