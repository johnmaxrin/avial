#!/usr/bin/env python3
"""Measures from how much work on a loop nest is faster on several OpenMP threads than on one: what the default of
dhir-parallelize-tasks' min-work (dialect/passes.td) is chosen from. Not a lit test, as it judges times: run it by hand
on an idle machine, with dhir-opt and dhir_runtime built.

  calibrate_min_work.py --work DIR [--policy active,passive] [--threads 2] [--smt] [--samples 21] [--csv OUT]

For each kind of body (copy, add, exp, matmul) and amount of work (as the pass counts it: iterations x ops in the body),
a function with one loop nest is compiled twice by the normal pipeline (build_and_run_mpi.sh): with
DHIR_TASK_PARALLEL_MIN_WORK=0, which gives it threads, and with a huge one, which does not. Each sample is a run of the
sequential program, on one core, and one of the threaded program, with each thread on a core of its own (--smt: on the
hardware threads of one core), in turn, so that both see the same drift of the clock frequency. In a run, every function
is warmed up and then called for --ms milliseconds.

Prints, per OMP_WAIT_POLICY, the median time per call of both and its spread (the distance between the first and the
third quartile), and the break-even of each kind: the least work at which, and at twice which, the threads are faster by
more than the larger of the two spreads. A call also has a fixed part (looking up the rank's node, the final barrier),
the same in both programs. One rank; uses the environment variables of env.sh (DHIR_BUILD_DIR, DHIR_KERNEL_OPT).
"""
import argparse, csv, os, pathlib, re, statistics, subprocess, sys, time

TOOLS = pathlib.Path(__file__).resolve().parent
ROWS = 256  # enough iterations that only the rows are shared out, and the columns stay a vectorized loop
MATMUL = 16  # the result is MATMUL x MATMUL
SEQUENTIAL = str(2**62)

# name: ops in the body, as dhir-parallelize-tasks counts them
KINDS = {"copy": 1, "add": 2, "exp": 17, "matmul": 3}


def shapes(kind, work):
    """The shapes of a function's memrefs, inputs first, for about this much work; None if it is too little."""
    cost = KINDS[kind]
    if kind == "matmul":
        depth = round(work / (cost * MATMUL * MATMUL))
        return [(MATMUL, depth), (depth, MATMUL), (MATMUL, MATMUL)] if depth else None
    rows = 16 if kind == "exp" else ROWS  # calls to libm, which are not vectorized
    cols = round(work / (cost * rows))
    return [(rows, cols)] * (3 if kind == "add" else 2) if cols else None


def function(kind, name, dims):
    types = [f"memref<{r}x{c}xf32>" for r, c in dims]
    values = [f"%{x}" for x in "abc"[:len(dims)]]
    op = {"copy": "copy", "add": "add", "exp": "exp", "matmul": "matmul"}[kind]
    return (f"func.func @{name}({', '.join(f'{v}: {t}' for v, t in zip(values, types))}) {{\n"
            f"  linalg.{op} ins({', '.join(values[:-1])} : {', '.join(types[:-1])}) outs({values[-1]} : {types[-1]})\n"
            "  return\n}\n")


def driver(points, ms):
    """A C program that prints `name microseconds-per-call` for every function."""
    code = ['#include "driver_utils.h"', "static float *buf(size_t n) {",
            "  float *p = aligned_alloc(64, (n * 4 + 63) / 64 * 64);",
            "  for (size_t i = 0; i < n; i++) p[i] = 0.5f;", "  return p;", "}",
            "#define TIME(name, call)                                                  \\",
            "  do {                                                                    \\",
            f"    double target = {ms} * 1e-3, t0, t = 0;                                \\",
            "    long calls = 1;                                                       \\",
            "    for (;; calls *= 2) { /* warm up, and find how many calls to time */  \\",
            "      t0 = MPI_Wtime();                                                   \\",
            "      for (long i = 0; i < calls; i++) call;                              \\",
            "      if ((t = MPI_Wtime() - t0) > target / 4) break;                     \\",
            "    }                                                                     \\",
            "    calls = (long)(calls * target / t) + 1;                               \\",
            "    t0 = MPI_Wtime();                                                     \\",
            "    for (long i = 0; i < calls; i++) call;                                \\",
            '    printf("%s %.6f\\n", name, (MPI_Wtime() - t0) / calls * 1e6);          \\',
            "  } while (0)"]
    main = ["int main(int argc, char **argv) {", "  MPI_Init(&argc, &argv);"]
    for name, dims in points:
        code.append(f"void {name}({', '.join(['MR2_T'] * len(dims))});")
        args = [f"MR2({x}, {r}, {c})" for x, (r, c) in zip("abc", dims)]
        main += ["  {"] + [f"    float *{x} = buf((size_t){r} * {c});" for x, (r, c) in zip("abc", dims)]
        call = f"{name}({', '.join(args)})"
        if name == points[0][0]:  # until the clock is up to speed
            main.append(f"    for (double t = MPI_Wtime(); MPI_Wtime() - t < 0.2;) {call};")
        main += [f'    TIME("{name}", {call});'] + [f"    free({x});" for x in "abc"[:len(dims)]] + ["  }"]
    return "\n".join(code + main + ["  MPI_Finalize();", "  return 0;", "}"]) + "\n"


def cores():
    """The hardware threads of each core this process may use."""
    usable, found = os.sched_getaffinity(0), {}
    for cpu in sorted(usable):
        path = pathlib.Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        found.setdefault(path.read_text().strip(), []).append(cpu)
    return list(found.values())


def busy_cpus(seconds=2):
    """How many CPUs' worth of time the machine is busy, over a few seconds."""
    def read():
        fields = [int(x) for x in open("/proc/stat").readline().split()[1:9]]
        return sum(fields), fields[3] + fields[4]
    total, idle = read()
    time.sleep(seconds)
    total2, idle2 = read()
    return (1 - (idle2 - idle) / (total2 - total)) * os.cpu_count()


def machine():
    def cpufreq(name):
        try:
            return pathlib.Path(f"/sys/devices/system/cpu/cpu0/cpufreq/{name}").read_text().strip()
        except OSError:
            return "?"
    model = re.search(r"model name\s*: (.*)", open("/proc/cpuinfo").read())
    return (f"{model[1] if model else 'unknown CPU'}; cores (hardware threads): {cores()}; governor "
            f"{cpufreq('scaling_governor')}, {cpufreq('scaling_min_freq')} to {cpufreq('scaling_max_freq')} kHz")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, type=pathlib.Path, help="directory for the programs")
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--log2-work", default="10,20", help="least and most work, as powers of two (default 10,20)")
    ap.add_argument("--policy", default="active,passive", help="OMP_WAIT_POLICY values (default active,passive)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--smt", action="store_true", help="put the threads on the hardware threads of one core")
    ap.add_argument("--samples", type=int, default=21)
    ap.add_argument("--ms", type=float, default=20, help="length of a sample (default 20)")
    ap.add_argument("--csv", type=pathlib.Path, help="write every sample here")
    args = ap.parse_args()

    if args.samples < 3:
        sys.exit("error: --samples must be at least 3")
    kinds = args.kinds.split(",")
    if set(kinds) - set(KINDS):
        sys.exit(f"error: --kinds takes some of {','.join(KINDS)}")
    low, high = (int(x) for x in args.log2_work.split(","))
    points = [(f"{kind}_{lg}", dims) for kind in kinds for lg in range(low, high + 1)
              if (dims := shapes(kind, 2**lg))]
    one = cores()[0]
    places = [[cpu] for cpu in one] if args.smt else cores()
    if len(places) < args.threads:
        sys.exit(f"error: only {len(places)} places for {args.threads} threads")
    places = places[:args.threads]

    args.work.mkdir(parents=True, exist_ok=True)
    mlir, c = args.work / "nests.mlir", args.work / "nests_driver.c"
    mlir.write_text("".join(function(name.split("_")[0], name, dims) for name, dims in points))
    c.write_text(driver(points, args.ms))
    env = {k: v for k, v in os.environ.items() if k not in ("DHIR_PIPELINE", "DHIR_CONFIG_KIND")}
    for prog, least in (("sequential", SEQUENTIAL), ("threaded", "0")):
        subprocess.run(["bash", str(TOOLS / "build_and_run_mpi.sh"), str(mlir), "--driver", str(c), "--np", "1",
                        "--build-only", str(args.work / prog)], check=True,
                       env={**env, "DHIR_TASK_PARALLEL_MIN_WORK": least})
    mpirun, impl = subprocess.run(["bash", "-c", 'source "$1/env.sh"; echo "$MPIRUN $DHIR_MPI_IMPL"', "_", str(TOOLS)],
                                  check=True, capture_output=True, text=True).stdout.split()

    def run(prog, policy, extra=None):
        omp = {"OMP_WAIT_POLICY": policy, "OMP_NUM_THREADS": "1" if prog == "sequential" else str(args.threads),
               "OMP_PROC_BIND": "close", "OMP_PLACES": ",".join("{%s}" % ",".join(map(str, p)) for p in places),
               **(extra or {})}
        flags = [f for k in omp for f in ("-x", k)] if impl == "openmpi" else []
        # The threaded program places its threads itself.
        cpus = set(one) if prog == "sequential" else {cpu for p in places for cpu in p}
        out = subprocess.run([mpirun, *(["--bind-to", "none"] if impl == "openmpi" else ["-bind-to", "none"]), *flags,
                              "-np", "1", str(args.work / prog)], env={**env, **omp}, check=True, capture_output=True,
                             text=True, preexec_fn=lambda: os.sched_setaffinity(0, cpus))
        return {l.split()[0]: float(l.split()[1]) for l in out.stdout.splitlines() if re.match(r"\w+_\d+ ", l)}, out

    print(f"- {machine()}\n- {args.samples} samples of {args.ms:g} ms; {args.threads} threads on places {places}, "
          f"sequential on {one}")
    affinity = run("threaded", "active", {"OMP_DISPLAY_AFFINITY": "true"})[1]
    bound = set(re.findall(r"thread \d+ .*", affinity.stdout + affinity.stderr))
    print("- OMP_DISPLAY_AFFINITY:", "; ".join(sorted(bound)))
    rows = []
    for policy in args.policy.split(","):
        load, busy = os.getloadavg()[0], busy_cpus()
        times = {}
        for sample in range(args.samples):
            for prog in ("sequential", "threaded") if sample % 2 == 0 else ("threaded", "sequential"):
                for name, us in run(prog, policy)[0].items():
                    times.setdefault((name, prog), []).append(us)
                    rows.append((policy, name, prog, sample, us))
        print(f"\n## OMP_WAIT_POLICY={policy}\n\nBefore: load average {load:.2f}, {busy:.2f} CPUs busy; after: "
              f"{busy_cpus():.2f} CPUs busy.\n\n| body | work | 1 thread (us) | spread | {args.threads} threads (us) | "
              "spread | speedup |\n|---|---|---|---|---|---|---|")
        faster = {kind: [] for kind in kinds}
        for name, _ in points:
            kind, lg = name.split("_")
            (one_t, one_s), (many_t, many_s) = ((statistics.median(t), q[2] - q[0]) for t in
                                                (times[name, "sequential"], times[name, "threaded"])
                                                for q in [statistics.quantiles(t, n=4)])
            if one_t - many_t > max(one_s, many_s):
                faster[kind].append(int(lg))
            print(f"| {kind} | 2^{lg} | {one_t:.3f} | {one_s:.3f} | {many_t:.3f} | {many_s:.3f} | "
                  f"{one_t / many_t:.2f} |")
        least = {kind: min((lg for lg in lgs if lg + 1 in lgs), default=None) for kind, lgs in faster.items()}
        print("\nBreak-even:", ", ".join(f"{kind} 2^{lg} ({2**lg})" if lg else f"{kind}: none up to 2^{high}"
                                         for kind, lg in least.items()), flush=True)
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            csv.writer(f).writerows([("policy", "nest", "program", "sample", "us"), *rows])


if __name__ == "__main__":
    main()
