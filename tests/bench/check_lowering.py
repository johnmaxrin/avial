#!/usr/bin/env python3
"""Translate or run the pinned CPU workloads without size or policy overrides."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import re
import subprocess

from kernels import SUITES, verified_corpus

ROOT = Path(__file__).resolve().parents[2]
STAGES = ["--affine-to-dhir", "--std-to-dhir", "--lower-replicate",
          "--lower-converge", "--dhir-to-mpi", "--lower-to-llvm"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SUITES)
    parser.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--native", action="store_true",
                        help="run the standard reference drivers with datasets under vendor/")
    args = parser.parse_args()
    if len(set(args.ranks)) != len(args.ranks) or min(args.ranks) < 1:
        parser.error("rank counts must be positive and distinct")
    env = subprocess.check_output([
        "bash", "-ec", 'source tests/tools/env.sh; printf "%s\\n" "$BUILD_DIR" "$DHIR_OPT" '
        '"$MLIR_TRANSLATE" "$DHIR_MPI_IMPL" "$(dh_llvm_tool mlir-opt mlir-opt-23)"'
    ], cwd=ROOT, text=True).splitlines()
    build, compiler, translate, abi, mlir_opt = env
    mode = "native" if args.native else "translation"
    out = (args.output or Path(build) / "corpus" / mode).resolve()
    out.mkdir(parents=True, exist_ok=True)
    inputs = [(s, p) for s, p in verified_corpus() if args.suite in (None, s)]
    expected = len(inputs) * len(args.ranks)
    passed = 0
    with (out / f"{mode}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["suite", "kernel", "sha256", "ranks", "mpi", "status"])
        for suite, src in inputs:
            digest = hashlib.sha256(src.read_bytes()).hexdigest()
            functions = set(re.findall(r"func\.func @([\w.$-]+)\(", src.read_text()))
            for ranks in args.ranks:
                cfg = ROOT / f"tests/configs/system_config_{ranks}_cpu.json"
                dest = out / f"{suite}_{src.stem}_{ranks}"
                dest.mkdir(exist_ok=True)
                lowered = dest / "lowered.mlir"
                ir = dest / "kernel.ll"
                commands = [[mlir_opt, src, "-o", os.devnull],
                            [compiler, src, cfg, "--affine-to-dhir", "-o", dest / "selected.mlir"],
                            [compiler, src, cfg, *STAGES, f"--mpi-impl={abi}", "-o", lowered],
                            [translate, "--mlir-to-llvmir", lowered, "-o", ir]]
                if args.native:
                    script = "run_bench.sh" if suite == "polybench" else f"{suite}/run_dhir.sh"
                    # Full-size Streamcluster can take over 26 minutes on two local ranks.
                    commands = [["timeout", "-k", "10", "2h", "bash", ROOT / "tests" / script,
                                 src.stem, str(ranks), "--workdir", dest]]
                with (dest / "log").open("w") as log:
                    try:
                        for cmd in commands:
                            print(*cmd, file=log, flush=True)
                            subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=log, check=True,
                                           timeout=None if args.native else 120)
                        if args.native:
                            # The driver wrapper validates the exit, name, ranks and RESULT line.
                            if suite == "parboil" and any("synthetic" in (dest / f).read_text()
                                                          for f in ("run.out", "run.err")):
                                raise ValueError("standard Parboil dataset unavailable")
                        else:
                            defined = set(re.findall(r"^define .*?@([\w.$-]+)\(", ir.read_text(), re.M))
                            if not functions or not functions <= defined:
                                raise ValueError(f"expected definitions {functions}, found {defined}")
                    except (OSError, subprocess.SubprocessError, ValueError) as exc:
                        print(exc, file=log)
                        print(f"FAIL {suite}/{src.stem} P={ranks}, see {dest / 'log'}")
                        status = "FAIL"
                    else:
                        passed += 1
                        status = "PASS"
                writer.writerow([suite, src.stem, digest, ranks, abi, status])
                stream.flush()
    action = "Verified" if args.native else "Translated"
    print(f"{action} {passed}/{expected} input and rank pairs using {abi}")
    return int(passed != expected)


if __name__ == "__main__":
    raise SystemExit(main())
