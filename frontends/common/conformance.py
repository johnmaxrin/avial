#!/usr/bin/env python3
"""Run models through a frontend and DHIR, and check them against the framework.

  conformance.py --models mlp,resnet18 --np 2,4 --work DIR [--report results.md]

For each model: export it (frontends/<frontend>/export.py, cached in DIR/<frontend>/<model>,
so the frontends can share a work dir without overwriting each other's exports), generate
its driver (emit_driver.py), then for each rank count compile it with DHIR's test
pipeline (tests/tools/build_and_run_mpi.sh, which uses the cluster config for that
count unless --config is given) and run it under mpirun. Prints one table row per
run and exits non-zero unless every run passes or is UNCHECKED. A run is UNCHECKED
when the cluster has GPU nodes under the mock GPU runtime (DHIR_CONFIG_KIND): its
kernels did not run, so nothing was compared, and the exit status says nothing
about its results.
"""
import argparse
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
RUN_MPI = REPO / "tests" / "tools" / "build_and_run_mpi.sh"
REASON = re.compile(r"error:|Assertion|mismatch|cannot|FAIL|not found")


def first_reason(text):
    for line in text.splitlines():
        if REASON.search(line):
            return line.strip()[:160]
    lines = [l for l in text.splitlines() if l.strip()]
    return lines[-1].strip()[:160] if lines else ""


def run(cmd, timeout, env=None):
    """Returns (exit code or None on timeout, output, seconds). env, if given, is the command's whole environment.
    The output goes to a temporary file, not a pipe, and bytes that are not UTF-8 are replaced. On a timeout the
    whole process group is killed, so mpirun and its ranks do not outlive the step; a descendant that left the
    group (setsid) cannot keep this function waiting, as it could on a pipe."""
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
        out = f"timed out after {timeout}s\n{out}"
    return rc, out, time.monotonic() - start


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True, help="comma-separated model names")
    ap.add_argument("--frontend", default="torch", help="directory under frontends/")
    ap.add_argument("--np", default="4", help="comma-separated rank counts")
    ap.add_argument("--config", type=pathlib.Path,
                    help="cluster config for every run (default: per rank count)")
    ap.add_argument("--work", required=True, type=pathlib.Path)
    ap.add_argument("--report", type=pathlib.Path, help="also write the table here")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per step")
    args = ap.parse_args()
    args.work = args.work.resolve()  # the programs run in a directory of their own

    exporter = REPO / "frontends" / args.frontend / "export.py"
    rows, statuses = [], []

    def record(model, np, status, diff="", seconds=0.0, reason=""):
        reason = reason.replace("|", "\\|")
        row = f"| {model} | {args.frontend} | {np} | {status} | {diff} | {seconds:.1f} | {reason} |"
        rows.append(row)
        statuses.append(status)
        print(row, flush=True)

    print("| model | frontend | np | status | max abs diff | seconds | reason |")
    print("|---|---|---|---|---|---|---|")
    for model in args.models.split(","):
        out = args.work / args.frontend / model
        rc, log, secs = run([sys.executable, str(exporter), "--model", model, "--out", str(out)],
                            args.timeout)
        if rc != 0:
            status = "EXPORT TIMEOUT" if rc is None else "EXPORT FAILED"
            record(model, "-", status, seconds=secs, reason=first_reason(log))
            continue
        driver = out / f"{model}_driver.c"
        function = json.loads((out / f"{model}.json").read_text())["function"]
        rc, log, _ = run([sys.executable, str(HERE / "emit_driver.py"), str(out / f"{model}.mlir"),
                          "--function", function, "-o", str(driver)], args.timeout)
        if rc != 0:
            record(model, "-", "DRIVER FAILED", reason=first_reason(log))
            continue
        for np in args.np.split(","):
            cmd = ["bash", str(RUN_MPI), str(out / f"{model}.mlir"), "--driver", str(driver),
                   "--np", np]
            if args.config:
                cmd += ["--config", str(args.config)]
            rc, log, secs = run(cmd + ["--", str(out / model)], args.timeout)
            diffs = re.findall(r"max abs diff (\S+)", log)
            status = "PASS" if rc == 0 else ("TIMEOUT" if rc is None else "FAIL")
            reason = "" if rc == 0 else first_reason(log)
            if rc == 0 and "MOCK-GPU-DONE" in log:
                # The cluster has GPU nodes (DHIR_CONFIG_KIND) and the mock GPU runtime ran no kernels: the
                # outputs, and so the diffs, mean nothing.
                status, diffs, reason = "UNCHECKED", [], "mock GPU runtime: kernels did not run"
            record(model, np, status, " ".join(diffs), secs, reason)

    if args.report:
        args.report.write_text("| model | frontend | np | status | max abs diff | seconds | reason |\n"
                               "|---|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n")
    sys.exit(0 if statuses and all(s in ("PASS", "UNCHECKED") for s in statuses) else 1)


if __name__ == "__main__":
    main()
