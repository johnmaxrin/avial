#!/usr/bin/env python3
"""
Runs every kernel at every rank count through tests/run_bench.sh, which checks
each result against a sequential reference, and writes one CSV row per run.

every kernel in the works list produces a timing row at P=1,2,4.
A row whose status is not PASS is not a slow result, and exit code is non zero

    python3 tests/eval_auto_parallel.py
    python3 tests/eval_auto_parallel.py --kernels gemm 3mm --ranks 1 4
    python3 tests/eval_auto_parallel.py --csv results.csv
    python3 tests/eval_auto_parallel.py --workdir /mnt/mtp/avial1/build/wd

--workdir is forwarded to run_bench.sh (--workdir). If omitted, run_bench.sh
uses its own temp dir (master-local /tmp). For distributed runs it must be a
path visible to every node (e.g. the NFS share), since the binary is compiled
there and executed by remote ranks.
"""

import argparse
import csv
import os
import signal
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN_BENCH = ROOT / "tests" / "run_bench.sh"

# kernels that lower to tasks and have a driver.
# "bicg", "floyd_warshall", "seidel", "symm", "trisolv", "trmm" still serial
KERNELS = ["gemm", "2mm", "3mm", "syr2k", "syrk", "mvt", "atax",
           "jacobi", "jacobi2d", "add2d", "doitgen", "gesummv", "gemver", "stream6",
           "bicg", "floyd_warshall", "seidel", "symm", "trisolv", "trmm"]

DEFAULT_RANKS = [1, 2, 4]

RESULT_RE = re.compile(
    r"^RESULT kernel=(\S+) ranks=(\d+) seconds=(\d+(?:\.\d+)?) status=(\S+) errors=(\d+)")


def run_one(kernel, ranks, config, workdir, timeout, dims=None, size=None):
    cmd = ["bash", str(RUN_BENCH), kernel, str(ranks)]
    if config:
        cmd += ["--config", config]
    if workdir:
        cmd += ["--workdir", workdir]
    if dims:
        cmd += ["--dims", dims]
    if size is not None:
        cmd += ["--size", str(size)]

    started = time.time()
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, cwd=ROOT, start_new_session=True) as proc:
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            return {"kernel": kernel, "ranks": ranks, "status": "TIMEOUT",
                    "errors": "", "seconds": "", "detail": f"exceeded {timeout}s"}

    results = [line for line in stdout.splitlines() if line.startswith("RESULT")]
    match = RESULT_RE.fullmatch(results[0]) if len(results) == 1 else None
    if (proc.returncode == 0 and match and match.group(1) == kernel
            and int(match.group(2)) == ranks and match.group(4) == "PASS"
            and int(match.group(5)) == 0):
        return {"kernel": kernel, "ranks": ranks, "status": "PASS",
                "errors": 0, "seconds": float(match.group(3)), "detail": ""}

    detail = (stderr.strip().splitlines() or ["no output"])[-1][:160]
    return {"kernel": kernel, "ranks": ranks, "status": "ERROR", "errors": "",
            "seconds": round(time.time() - started, 3), "detail": detail}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", nargs="+", default=KERNELS)
    ap.add_argument("--ranks", nargs="+", type=int, default=DEFAULT_RANKS)
    ap.add_argument("--dims", default=None,
                    help="dimension overrides e.g. M=2048,N=2048 or single integer")
    ap.add_argument("--size", type=int, default=None,
                    help="symmetric dimension override across all dimensions")
    ap.add_argument("--config", default=None,
                    help="fixed system config; default generates one per rank count")
    ap.add_argument("--workdir", default=None,
                    help="workdir forwarded to run_bench.sh (--workdir); if omitted, "
                         "run_bench.sh uses its own temp dir. For distributed runs pass "
                         "a path visible to all nodes (e.g. on the NFS share)")
    ap.add_argument("--csv", default=str(ROOT / "tests" / "bench" / "results.csv"))
    ap.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args()

    if len(set(args.kernels)) != len(args.kernels) or len(set(args.ranks)) != len(args.ranks):
        ap.error("kernel and rank selections must be distinct")
    rows = []
    failures = []

    print(f"{'kernel':<10} {'P':>3}  {'status':<8} {'seconds':>10}  detail")
    print("-" * 64)

    for kernel in args.kernels:
        for ranks in args.ranks:
            row = run_one(kernel, ranks, args.config, args.workdir, args.timeout,
                          dims=args.dims, size=args.size)
            rows.append(row)

            secs = f"{row['seconds']:.6f}" if isinstance(row["seconds"], float) else ""
            print(f"{row['kernel']:<10} {row['ranks']:>3}  {row['status']:<8} "
                  f"{secs:>10}  {row['detail']}")
            sys.stdout.flush()

            if row["status"] != "PASS":
                failures.append(row)

    config_name = Path(args.config).name if args.config else "generated"
    with open(args.csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["kernel", "P", "config", "strategy", "status", "errors", "seconds"])
        for r in rows:
            w.writerow([r["kernel"], r["ranks"], config_name, "default",
                        r["status"], r["errors"], r["seconds"]])

    print("-" * 64)
    passed = sum(1 for r in rows if r["status"] == "PASS")
    print(f"{passed}/{len(rows)} verified correct   ->  {args.csv}")

    if failures:
        print("\nnot verified:")
        for r in failures:
            print(f"  {r['kernel']} P={r['ranks']}: {r['status']} {r['detail']}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
