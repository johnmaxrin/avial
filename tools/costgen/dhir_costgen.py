#!/usr/bin/env python3
"""Compute DHIR device costs for a cluster configuration (issue #9).

DHIR splits work across nodes with weight = 1 / cost, so `cost` is a node's
relative time per unit of work: the fastest node gets 1.0, a node that takes
three times as long gets 3.0.

Two steps:

  1. measure: run short benchmarks on a node and save a profile.
       dhir_costgen.py measure --out node2.json [--prefix "taskpolicy -b"]
     Run this once on every node (or, to emulate a slower node on one Mac,
     with --prefix "taskpolicy -b" so it runs on the efficiency cores).

     Optionally calibrate with the real kernel: build the DHIR program for a
     single node, then time it on every node. The time is added to the profile.
       dhir_costgen.py measure --out node2.json --kernel-name gemm \
           --kernel "./gemm_1node" [--prefix "taskpolicy -b"] \
           [--time-regex 'Slowest rank: ([0-9.]+)']
     --time-regex reads the time the program prints; without it the tool uses
     wall-clock time, which also counts start-up.

  2. assign: read the cluster config plus one profile per node and write the
     config back with `cost` filled in.
       dhir_costgen.py assign --config in.json --profiles node0=p0.json \
           node1=p0.json node2=p2.json --workload stencil --out out.json

Cost model (roofline). A kernel with arithmetic intensity I (floating-point
operations per byte moved) takes, per unit of work,
    t = max(1 / F, 1 / (I * B))
where F is the node's arithmetic rate (GFLOP/s, from the `fma` test) and B its
memory bandwidth (GB/s, from the `triad` test on a large array). Costs are
t divided by the smallest t, so the fastest node is 1.0.

If every node's profile has a kernel time for the chosen --workload, assign
uses those times directly (cost = time / fastest time) instead of the roofline.
This captures effects that two benchmarks miss: on an Apple M4, DHIR's GEMM is
6.5x slower on an efficiency core, while the roofline predicts 4.6x, because
the generated loop keeps its running sum in memory and the cores handle that
very differently.

Why measure instead of reading spec sheets: on an Apple M4 the efficiency cores
run at ~1.5x lower clock than the performance cores, but measured 4-5x slower,
because the cores also differ in width and cache. See docs/cost_model.md.
"""
import argparse
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MICROBENCH_DIR = HERE  # microbench.c lives next to this script

# Arithmetic intensity (FLOP per byte) for the workload classes the tool knows.
# stencil: 1-D Jacobi does 3 flops per element and moves ~8 bytes of f32
#          (one new value read, one written), so ~0.4. Memory-bound.
# gemm:    a blocked matrix multiply reuses data heavily; it is compute-bound,
#          so any large value gives the same result.
WORKLOADS = {"stencil": 0.4, "gemm": 50.0}


def build_microbench():
    exe = os.path.join(MICROBENCH_DIR, "microbench")
    src = os.path.join(MICROBENCH_DIR, "microbench.c")
    if not os.path.exists(exe) or os.path.getmtime(exe) < os.path.getmtime(src):
        subprocess.run(["clang", "-O2", "-o", exe, src], check=True)
    return exe


def run_once(cmd):
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    m = re.search(r"([\d.]+) (GB/s|GFLOP/s)", out)
    if not m:
        sys.exit(f"could not parse benchmark output: {out!r}")
    return float(m.group(1))


def time_kernel(cmd, runs, time_regex=None):
    """Seconds for each of `runs` executions of cmd.

    With time_regex, read the time the program reports (first group of the
    regex in its output); otherwise use wall-clock time, which also counts
    process and MPI start-up (~0.4 s here) and so pulls cost ratios toward 1.
    """
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
        wall = time.perf_counter() - t0
        if time_regex:
            m = re.search(time_regex, out)
            if not m:
                sys.exit(f"--time-regex {time_regex!r} not found in output: {out!r}")
            times.append(float(m.group(1)))
        else:
            times.append(wall)
    return times


def measure_kernel(args, prefix):
    # Add to an existing profile, so microbenchmark results are kept.
    profile = {}
    if os.path.exists(args.out):
        with open(args.out) as f:
            profile = json.load(f)
    values = time_kernel(prefix + shlex.split(args.kernel), args.runs, args.time_regex)
    kernels = profile.setdefault("kernels", {})
    kernels[args.kernel_name] = {
        "cmd": args.kernel,
        "prefix": args.prefix or "",
        "time_regex": args.time_regex or "",
        "seconds": statistics.median(values),
        "seconds_all": [round(v, 4) for v in values],
    }
    print(f"kernel {args.kernel_name}: median {statistics.median(values):.3f} s"
          f" from {[round(v, 3) for v in values]}")
    with open(args.out, "w") as f:
        json.dump(profile, f, indent=2)
    print(f"wrote {args.out}")


def measure(args):
    prefix = shlex.split(args.prefix) if args.prefix else []
    if args.kernel:
        if not args.kernel_name:
            sys.exit("--kernel needs --kernel-name (the workload name used by assign)")
        return measure_kernel(args, prefix)
    exe = build_microbench()
    tests = {
        "triad_gbps": [exe, "triad", str(args.triad_mb)],
        "fma_gflops": [exe, "fma"],
    }
    profile = {}
    if os.path.exists(args.out):  # keep kernel timings measured earlier
        with open(args.out) as f:
            profile = {"kernels": json.load(f).get("kernels", {})}
    profile.update({"prefix": args.prefix or "", "runs": args.runs, "triad_mb": args.triad_mb})
    for key, cmd in tests.items():
        values = [run_once(prefix + cmd) for _ in range(args.runs)]
        # Median, because single runs on a shared machine are noisy.
        profile[key] = statistics.median(values)
        profile[key + "_all"] = values
        print(f"{key}: median {profile[key]:.2f} from {[round(v, 2) for v in values]}")
    with open(args.out, "w") as f:
        json.dump(profile, f, indent=2)
    print(f"wrote {args.out}")


def compute_costs(profiles, intensity):
    """profiles: {node_id: {"triad_gbps": B, "fma_gflops": F}} -> {node_id: cost}"""
    times = {}
    for node, p in profiles.items():
        compute_time = 1.0 / p["fma_gflops"]
        memory_time = 1.0 / (intensity * p["triad_gbps"])
        times[node] = max(compute_time, memory_time)
    fastest = min(times.values())
    return {node: t / fastest for node, t in times.items()}


def assign(args):
    with open(args.config) as f:
        config = json.load(f)
    node_ids = config["cluster"]["node_ids"]

    profiles = {}
    for item in args.profiles:
        node, _, path = item.partition("=")
        if node not in node_ids:
            sys.exit(f"{node} is not in the config (nodes: {node_ids})")
        with open(path) as f:
            profiles[node] = json.load(f)
    missing = [n for n in node_ids if n not in profiles]
    if missing:
        sys.exit(f"no profile given for: {missing}")

    w = args.workload
    calibrated = (args.intensity is None and
                  all(w in p.get("kernels", {}) for p in profiles.values()))
    if calibrated:
        # Measured kernel times: cost is simply time relative to the fastest node.
        times = {n: p["kernels"][w]["seconds"] for n, p in profiles.items()}
        fastest = min(times.values())
        costs = {n: t / fastest for n, t in times.items()}
        method = f"calibrated with the {w} kernel"
    else:
        if args.intensity is None and w not in WORKLOADS:
            sys.exit(f"no kernel timing for '{w}' on every node, and no roofline "
                     f"intensity for it (known: {sorted(WORKLOADS)}); pass --intensity")
        intensity = args.intensity if args.intensity is not None else WORKLOADS[w]
        costs = compute_costs(profiles, intensity)
        method = f"roofline, intensity {intensity} FLOP/byte"
    for node in node_ids:
        config["nodes"][node]["cost"] = round(costs[node], 3)
        p = profiles[node]
        detail = (f"kernel {p['kernels'][w]['seconds']:.3f} s" if calibrated else
                  f"triad {p['triad_gbps']:.1f} GB/s, fma {p['fma_gflops']:.2f} GFLOP/s")
        print(f"{node}: {detail} -> cost {costs[node]:.3f}")
    with open(args.out, "w") as f:
        json.dump(config, f, indent=2)
    print(f"workload {w} ({method}); wrote {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("measure", help="benchmark this node and save a profile")
    m.add_argument("--out", required=True)
    m.add_argument("--prefix", help='command prefix, e.g. "taskpolicy -b"')
    m.add_argument("--runs", type=int, default=5)
    m.add_argument("--triad-mb", type=float, default=256,
                   help="array size for the bandwidth test (default: 256 MB, main memory)")
    m.add_argument("--kernel", help="instead of the microbenchmarks, time this command "
                   "(a single-node DHIR build of the workload) and add it to the profile")
    m.add_argument("--kernel-name", help="workload name for --kernel, e.g. gemm")
    m.add_argument("--time-regex", help="read the kernel time from the program's output "
                   "(first group), e.g. 'Slowest rank: ([0-9.]+)'; default: wall clock")
    m.set_defaults(func=measure)

    a = sub.add_parser("assign", help="fill in costs in a cluster config")
    a.add_argument("--config", required=True)
    a.add_argument("--profiles", nargs="+", required=True, metavar="NODE=PROFILE.json")
    a.add_argument("--workload", default="stencil",
                   help="kernel name measured with --kernel, or a roofline class: "
                        + ", ".join(sorted(WORKLOADS)))
    a.add_argument("--intensity", type=float, help="override arithmetic intensity (FLOP/byte)")
    a.add_argument("--out", required=True)
    a.set_defaults(func=assign)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
