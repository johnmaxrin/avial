#!/usr/bin/env python3
"""Summarise repeated bench.py runs: how much the timings vary between them.

  bench_variance.py --title TITLE [--csv OUT] RUN_DIR...

Each RUN_DIR is one bench.py --out directory. Its summary.csv rows are grouped
by model, frontend, ranks and threads; for each group the Markdown table on
stdout (and the CSV, with --csv) gives the number of runs that passed, the
mean, min and max of the per-call time over them, its coefficient of variation
(sample standard deviation / mean, "-" with fewer than 2 runs), the mean first
call and MPI share, and how many runs did not pass. The CI benchmark job
(.github/workflows/linalg-bench.yml) runs it over its runners' results.
"""
import argparse
import csv
import pathlib
import statistics
import sys

FIELDS = ["model", "frontend", "ranks", "threads", "runs", "per_call_mean_ms", "per_call_min_ms",
          "per_call_max_ms", "cv_percent", "first_call_mean_ms", "mpi_share_mean", "failed"]
HEADER = ["model", "frontend", "ranks", "threads", "runs", "per call mean (ms)", "min (ms)", "max (ms)",
          "CV (%)", "first call mean (ms)", "MPI share mean", "failed"]


def mean_or_blank(values, fmt):
    return fmt.format(statistics.fmean(values)) if values else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--title", required=True, help="Markdown heading for the table")
    ap.add_argument("--csv", type=pathlib.Path, help="also write the table as CSV here")
    ap.add_argument("dirs", nargs="+", type=pathlib.Path, help="bench.py --out directories")
    args = ap.parse_args()

    groups = {}
    runs = 0
    for d in args.dirs:
        path = d / "summary.csv"
        if not path.is_file():
            print(f"bench_variance.py: warning: no summary.csv in {d}", file=sys.stderr)
            continue
        runs += 1
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                key = (row["model"], row["frontend"], int(row["ranks"]), int(row["threads"]))
                g = groups.setdefault(key, {"per_call": [], "first": [], "share": [], "failed": 0})
                if row["status"] != "PASS":
                    g["failed"] += 1
                    continue
                g["per_call"].append(float(row["per_call_ms"]))
                g["first"].append(float(row["first_call_ms"]))
                if row["mpi_share"]:
                    g["share"].append(float(row["mpi_share"]))
    if runs == 0:
        sys.exit("bench_variance.py: error: no summary.csv in any of the directories given")

    rows = []
    for key in sorted(groups):
        g = groups[key]
        pc = g["per_call"]
        cv = ""
        if len(pc) >= 2 and statistics.fmean(pc) > 0:
            cv = f"{100 * statistics.stdev(pc) / statistics.fmean(pc):.1f}"
        # Per-call times to 0.1 us, as the driver prints them: small models take a few microseconds.
        rows.append(dict(zip(FIELDS, [
            *map(str, key), str(len(pc)), mean_or_blank(pc, "{:.4f}"),
            f"{min(pc):.4f}" if pc else "", f"{max(pc):.4f}" if pc else "", cv,
            mean_or_blank(g["first"], "{:.3f}"), mean_or_blank(g["share"], "{:.3f}"), str(g["failed"])])))

    print(f"## {args.title}\n")
    print(f"Runs: {runs}.\n")
    print("| " + " | ".join(HEADER) + " |")
    print("|" + "---|" * len(HEADER))
    for r in rows:
        print("| " + " | ".join(r[k] or "-" for k in FIELDS) + " |")
    print()

    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
