#!/usr/bin/env python3
"""Run models through a frontend and DHIR, and check them against the framework.

  conformance.py --models mlp,resnet18 --np 2,4 --work DIR [--report results.md]
  conformance.py --from-manifest [--frontend FE] [--tier 2,3] [--local-only] [--filter REGEX] --work DIR ...

For each model: export it (frontends/<frontend>/export.py, cached in DIR/<frontend>/<model>,
so the frontends can share a work dir without overwriting each other's exports; run by the
interpreter its frontend.toml names, see frontends.py), generate
its driver (emit_driver.py), then for each rank count compile it with DHIR's test
pipeline (tests/tools/build_and_run_mpi.sh, which uses the cluster config for that
count unless --config is given) and run it under mpirun. Prints one table row per
run and exits non-zero unless every run passes or is UNCHECKED. A run is UNCHECKED
when the cluster has GPU nodes under the mock GPU runtime (DHIR_CONFIG_KIND): its
kernels did not run, so nothing was compared, and the exit status says nothing
about its results.

--from-manifest takes the models and their rank counts from the frontends' manifests
(manifest.py). With --report FILE.md it also writes the rows as JSON, to FILE.json.
With --unsupported it runs the models they record as unsupported instead. One that still
fails with the recorded diagnostic (in the export if that is the recorded stage, else
after it) is UNSUPPORTED, which is no error. Any other outcome is one: INCONCLUSIVE if
the model timed out or was killed without that diagnostic, or passed on CPU nodes while
the recorded stage is "mock GPU" (which needs DHIR_CONFIG_KIND=hetero or gpu), else
CHANGED: the entry is out of date. Nothing limits the memory they take, and one that is
recorded because it takes too much needs a limit (ulimit -v) to fail as recorded;
--filter chooses among them, and --local-only leaves those out.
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

import manifest  # same directory; standard library only

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
RUN_MPI = REPO / "tests" / "tools" / "build_and_run_mpi.sh"
REASON = re.compile(r"^timed out after|error:|Assertion|mismatch|cannot|FAIL|not found")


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
    group (setsid) cannot keep this function waiting, as it could on a pipe. The output of a command that was killed,
    e.g. because the machine ran out of memory, ends with "Killed", as a shell reports it. If another signal ended the
    command, the output ends with an error line that names the signal and repeats the last line before it."""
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
    elif rc == -signal.SIGKILL:
        out += "\nKilled\n"
    elif rc < 0:
        last = next((line.strip() for line in reversed(out.splitlines()) if line.strip()), "none")
        out += f"\nerror: ended by {signal.Signals(-rc).name}; last line: {last}\n"
    return rc, out, time.monotonic() - start


def judge_unsupported(entry, status, reason, log):
    """The (status, reason) to report for a model that the manifest entry records as unsupported, from those of its run
    and the output of the step that failed."""
    failed = status not in ("PASS", "UNCHECKED")
    in_recorded_step = status.startswith("EXPORT") == (entry.stage == "export")
    if failed and in_recorded_step and entry.diagnostic in log:
        return "UNSUPPORTED", reason
    outcome = f"{status}: {reason}" if reason else status
    reason = f"{outcome}; recorded as: {entry.stage}: {entry.diagnostic}"
    stopped = failed and ("TIMEOUT" in status or re.search(r"\bKilled\b", log))
    # On CPU nodes there is no mock GPU runtime to fail under.
    wrong_cluster = status == "PASS" and entry.stage == "mock GPU"
    return "INCONCLUSIVE" if stopped or wrong_cluster else "CHANGED", reason


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", help="comma-separated model names (required without --from-manifest)")
    ap.add_argument("--frontend", help="directory under frontends/ (default: torch; with --from-manifest: all)")
    ap.add_argument("--np", help="comma-separated rank counts (default: 4; with --from-manifest: those of "
                    "each entry)")
    ap.add_argument("--config", type=pathlib.Path,
                    help="cluster config for every run (default: per rank count)")
    ap.add_argument("--work", required=True, type=pathlib.Path)
    ap.add_argument("--report", type=pathlib.Path, help="also write the table here")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per step")
    ap.add_argument("--rtol", type=float, help="relative tolerance of float outputs (default: with --from-manifest the "
                    "entry's, if it has one; else the one the model was exported with)")
    ap.add_argument("--atol", type=float, help="absolute tolerance of float outputs (default: as for --rtol)")
    manifest.add_selection(ap)
    ap.add_argument("--unsupported", action="store_true",
                    help="with --from-manifest: check that the unsupported models still fail as recorded "
                    "(without a limit on their memory, see above)")
    args = ap.parse_args()
    args.work = args.work.resolve()  # the programs run in a directory of their own
    if args.from_manifest and args.report and args.report.suffix == ".json":
        ap.error("--report is the Markdown file; its rows also go to the same name with .json")
    given = manifest.tolerance_options(args.rtol, args.atol)
    runs = manifest.runs(ap, args, [4], unsupported=args.unsupported)
    rows, results = [], []

    def record(model, np, status, diffs=(), seconds=0.0, reason="", log=""):
        """np: None if the model did not get as far as a run. diffs: the "max abs diff" of each output, as the driver
        printed them. log: the output of the step that failed."""
        if unsupported:
            status, reason = judge_unsupported(unsupported, status, reason, log)
        escaped = reason.replace("|", "\\|")
        row = f"| {model} | {frontend.name} | {np or '-'} | {status} | {' '.join(diffs)} | {seconds:.1f} | {escaped} |"
        rows.append(row)
        results.append({"frontend": frontend.name, "model": model, "np": np, "status": status,
                        "diff": manifest.worst_diff(diffs), "seconds": round(seconds, 1), "reason": reason})
        print(row, flush=True)

    print("| model | frontend | np | status | max abs diff | seconds | reason |")
    print("|---|---|---|---|---|---|---|")
    for frontend, python, model, nps, tolerances, unsupported in runs:
        out = args.work / frontend.name / model
        rc, log, secs = run([python, str(frontend.script), "--model", model, "--out", str(out)], args.timeout)
        if rc != 0:
            status = "EXPORT TIMEOUT" if rc is None else "EXPORT FAILED"
            record(model, None, status, seconds=secs, reason=first_reason(log), log=log)
            continue
        if not (out / f"{model}.json").is_file():
            record(model, None, "EXPORT FAILED", seconds=secs, reason=f"the exporter wrote no {model}.json")
            continue
        driver = out / f"{model}_driver.c"
        function = json.loads((out / f"{model}.json").read_text())["function"]
        # The tolerances given here override the entry's: argparse keeps the last value of an option.
        rc, log, _ = run([sys.executable, str(HERE / "emit_driver.py"), str(out / f"{model}.mlir"),
                          "--function", function, *tolerances, *given, "-o", str(driver)], args.timeout)
        if rc != 0:
            record(model, None, "DRIVER FAILED", reason=first_reason(log), log=log)
            continue
        for np in nps:
            cmd = ["bash", str(RUN_MPI), str(out / f"{model}.mlir"), "--driver", str(driver),
                   "--np", str(np)]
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
            record(model, np, status, diffs, secs, reason, log)

    if args.report:
        args.report.write_text("| model | frontend | np | status | max abs diff | seconds | reason |\n"
                               "|---|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n")
        if args.from_manifest:
            manifest.write_json(args.report.with_suffix(".json"), results)
    sys.exit(0 if results and all(r["status"] in ("PASS", "UNCHECKED", "UNSUPPORTED") for r in results) else 1)


if __name__ == "__main__":
    main()
