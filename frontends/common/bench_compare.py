#!/usr/bin/env python3
"""Compare the timings of the same models through different frontends.

  bench_compare.py [--csv OUT] RUN_DIR...

Each RUN_DIR is one bench.py --out directory. For each group of frontends that export the same builders (one frontend
and those whose frontend.toml names it in models_from), a Markdown table on stdout has a line for each model, number
of ranks and number of threads that several of them ran. It has the per-call time of each frontend (the mean over the
runs that passed, with the number that failed if any did; "failed" if none passed, "-" if it did not run) and its
ratio to that of the frontend the builders belong to: 1.10 is 10% slower. --csv writes the same as CSV, one line per
frontend. The timings only compare if the runs were made on one machine. .github/workflows/frontend-bench.yml shows
the tables on its summary page.
"""
import argparse
import csv
import pathlib
import statistics
import sys

import frontends

FIELDS = ["model", "ranks", "threads", "frontend", "runs", "per_call_mean_ms", "ratio", "failed"]


def read(dirs):
    """{(model, ranks, threads): {frontend: ([per-call ms of each run that passed], how many did not)}}"""
    cells = {}
    for d in dirs:
        path = d / "summary.csv"
        if not path.is_file():
            print(f"bench_compare.py: warning: no summary.csv in {d}", file=sys.stderr)
            continue
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                key = (row["model"], int(row["ranks"]), int(row["threads"]))
                times, failed = cells.setdefault(key, {}).get(row["frontend"], ([], 0))
                if row["status"] == "PASS":
                    times = times + [float(row["per_call_ms"])]
                else:
                    failed += 1
                cells[key][row["frontend"]] = (times, failed)
    return cells


def compare(cells, registry):
    """{frontend that owns the builders: its rows}. A row has the fields of FIELDS, one row per frontend; only models
    that several frontends of the group ran are there."""
    owner = {fe.name: fe.models_from or fe.name for fe in registry.values()}
    tables = {}
    for (model, ranks, threads), by_frontend in sorted(cells.items()):
        groups = {}
        for fe in by_frontend:
            groups.setdefault(owner.get(fe, fe), []).append(fe)
        for group, members in sorted(groups.items()):
            if len(members) < 2:
                continue
            members.sort(key=lambda fe: (fe != group, fe))
            means = {fe: statistics.fmean(by_frontend[fe][0]) if by_frontend[fe][0] else None for fe in members}
            base = means.get(group)
            for fe in members:
                tables.setdefault(group, []).append({
                    "model": model, "ranks": ranks, "threads": threads, "frontend": fe,
                    "runs": len(by_frontend[fe][0]), "per_call_mean_ms": means[fe],
                    "ratio": means[fe] / base if base and means[fe] is not None else None,
                    "failed": by_frontend[fe][1]})
    return tables


def markdown(group, rows):
    """The table of one group of frontends: a line per model, ranks and threads, two columns per frontend."""
    others = sorted({r["frontend"] for r in rows} - {group})
    columns = ([group] if any(r["frontend"] == group for r in rows) else []) + others
    lines = {}
    for r in rows:
        lines.setdefault((r["model"], r["ranks"], r["threads"]), {})[r["frontend"]] = r

    def time(r):
        if r is None:
            return "-"
        if r["per_call_mean_ms"] is None:
            return "failed"
        return f"{r['per_call_mean_ms']:.4f}" + (f" ({r['failed']} failed)" if r["failed"] else "")

    def ratio(r):
        return "-" if r is None or r["ratio"] is None else f"{r['ratio']:.2f}"

    out = [f"## The {group} frontend's models through {', '.join(columns)}", "",
           "| " + " | ".join(["model", "ranks", "threads"] + [f"{fe} (ms)" for fe in columns] +
                             [f"{fe} / {group}" for fe in others]) + " |",
           "|" + "---|" * (3 + len(columns) + len(others))]
    for (model, ranks, threads), by_frontend in lines.items():
        out.append("| " + " | ".join([model, str(ranks), str(threads)] + [time(by_frontend.get(fe)) for fe in columns] +
                                     [ratio(by_frontend.get(fe)) for fe in others]) + " |")
    return out + [""]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=pathlib.Path, help="also write the comparison as CSV here")
    ap.add_argument("dirs", nargs="+", type=pathlib.Path, help="bench.py --out directories")
    args = ap.parse_args()
    try:
        registry = frontends.discover()
    except frontends.RegistryError as e:
        sys.exit(f"bench_compare.py: error: {e}")
    cells = read(args.dirs)
    if not cells:
        sys.exit("bench_compare.py: error: no timings in any of the directories given")
    tables = compare(cells, registry)
    if not tables:
        print("No model ran through several frontends.\n")
    for group, rows in tables.items():
        print("\n".join(markdown(group, rows)))
    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            w.writeheader()
            for rows in tables.values():
                w.writerows({k: "" if v is None else v for k, v in r.items()} for r in rows)


if __name__ == "__main__":
    main()
