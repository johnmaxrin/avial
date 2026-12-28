#!/usr/bin/env python3
"""One Markdown table of the results of the CI jobs that ran the generated tests.

  ci_summary.py --jobs JOBS RESULTS

JOBS is a file with the jobs that `manifest.py ci-matrix` planned (one JSON list per line), RESULTS a directory with
what lit's --output wrote for each, as <id>.json. The table, on stdout, has a line for every job, also for one that
left no results; the tests that did not pass follow. Exits non-zero if a job did not run all the tests planned for it.
.github/workflows/frontend-tests.yml shows the table on its summary page. Standard library only.
"""
import argparse
import json
import pathlib
import sys

PASSED = ("PASS", "FLAKYPASS", "XFAIL")
UNSUPPORTED = ("UNSUPPORTED", "SKIPPED", "EXCLUDED")


def test_name(name):
    """'zoo/tosa/mlp_tosa.test' for lit's 'DHIR :: linalg/zoo/tosa/mlp_tosa.test'."""
    return name.split(" :: ")[-1].removeprefix("linalg/")


def results(path):
    """The tests in a file of lit's --output, or a text that says why there are none."""
    try:
        text = path.read_text()
    except OSError:
        return "no results: the job stopped before its tests ended"
    try:
        tests = json.loads(text)["tests"]
        return [{"code": t["code"], "name": t["name"], "elapsed": t.get("elapsed") or 0} for t in tests]
    except (ValueError, KeyError, TypeError, AttributeError):
        return "its results cannot be read"


def summarise(jobs, directory):
    """The lines of the page, and one for each job that did not run what was planned."""
    if not jobs:
        return ["No generated test to run."], []
    lines = ["| job | tests | passed | failed | unsupported | minutes | slowest test |", "|---|---|---|---|---|---|---|"]
    bad, short = [], []
    for job in jobs:
        tests = results(directory / f"{job['id']}.json")
        if isinstance(tests, str):
            lines.append(f"| {job['id']} | {job['tests']} | - | - | - | - | {tests} |")
            short.append(f"{job['id']}: {tests}")
            continue
        passed = [t for t in tests if t["code"] in PASSED]
        unsupported = [t for t in tests if t["code"] in UNSUPPORTED]
        failed = [t for t in tests if t["code"] not in PASSED + UNSUPPORTED]
        bad += [(job["id"], t) for t in failed + unsupported]
        slowest = max(tests, key=lambda t: t["elapsed"], default=None)
        ran = str(len(tests))
        if len(tests) != job["tests"]:
            ran += f" of {job['tests']}"
            short.append(f"{job['id']} ran {ran} planned tests")
        lines.append(f"| {job['id']} | {ran} | {len(passed)} | {len(failed)} | {len(unsupported)} | "
                     f"{sum(t['elapsed'] for t in tests) / 60:.1f} | " +
                     (f"{test_name(slowest['name'])} ({slowest['elapsed']:.0f} s) |" if slowest else "- |"))
    if bad:
        lines += ["", "Tests that did not pass (their output is in the jobs' logs and artifacts):", ""]
        lines += [f"- {test_name(t['name'])}: {t['code']} in {job}" for job, t in bad]
    return lines, short


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", required=True, type=pathlib.Path, help="the planned jobs, one JSON list per line")
    ap.add_argument("results", type=pathlib.Path, help="directory of lit's results, <id>.json")
    args = ap.parse_args()
    jobs = [j for line in args.jobs.read_text().splitlines() if line.strip() for j in json.loads(line)]
    lines, short = summarise(jobs, args.results)
    print("\n".join(lines))
    if short:
        sys.exit("\n".join(f"ci_summary.py: error: {s}" for s in short))


if __name__ == "__main__":
    main()
