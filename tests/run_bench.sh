#!/usr/bin/env bash
#
# Build and run given DHIR kernel at given rank
#
#   tests/run_bench.sh <kernel> <ranks> [options]
#
# Pipeline:
#   kernels.py  -> bench_sizes.h   (sizes parsed from the kernel's own .mlir)
#   dhir-opt    -> LLVM dialect
#   mlir-translate -> .ll
#   llc         -> .o
#   mpicxx      -> link driver + libdhir_runtime.a + MPI
#   mpirun -np <ranks>
#
# Prints one verified RESULT and fails on a driver error or missing result.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH="$ROOT/tests/bench"
source "$BENCH/env.sh"

usage() {
    cat >&2 <<EOF
usage: $(basename "$0") <kernel> <ranks> [--config FILE] [--workdir DIR] [--keep] [--verbose]

  --config FILE   system config JSON; default: generated with <ranks> uniform nodes
  --workdir DIR   where to put intermediates; default: a temp dir
  --keep          keep intermediates and print their location
  --verbose       echo each pipeline stage
  --reuse-build   with --workdir, skip the compile pipeline when that directory
                  already holds a binary built for this kernel and these sizes
                  (repeated timings of one configuration then compile once)
EOF
    exit 2
}

[[ $# -ge 2 ]] || usage
KERNEL="$1"; RANKS="$2"; shift 2

[[ $RANKS =~ ^[1-9][0-9]*$ ]] || die "ranks must be positive"
CONFIG=""; WORKDIR=""; KEEP=0; VERBOSE=0; DIMS=""; SIZE=""; REUSE=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)  CONFIG="$2"; shift 2 ;;
        --workdir) WORKDIR="$2"; shift 2 ;;
        --keep)    KEEP=1; shift ;;
        --verbose) VERBOSE=1; shift ;;
        --dims)    DIMS="$2"; shift 2 ;;
        --size)    SIZE="$2"; shift 2 ;;
        --reuse-build) REUSE=1; shift ;;
        *) echo "unknown option: $1" >&2; usage ;;
    esac
done

SRC="$BENCH/polybench/$KERNEL.mlir"
DRIVER="$BENCH/drivers/${KERNEL}_main.cc"
[[ $KERNEL =~ ^[[:alnum:]_]+$ ]] || die "invalid kernel name"
[[ -f "$SRC"    ]] || { echo "no kernel source: $SRC" >&2; exit 2; }
[[ -f "$DRIVER" ]] || { echo "no driver: $DRIVER" >&2; exit 2; }
[[ -x "$DHIR_OPT" ]] || { echo "no dhir-opt: $DHIR_OPT (build first)" >&2; exit 2; }
[[ -f "$RUNTIME"  ]] || { echo "no runtime: $RUNTIME (build first)" >&2; exit 2; }

if [[ -z "$WORKDIR" ]]; then
    WORKDIR="$(mktemp -d)"
    [[ $KEEP -eq 1 ]] || trap 'rm -rf "$WORKDIR"' EXIT
fi
mkdir -p "$WORKDIR"

say() { [[ $VERBOSE -eq 1 ]] && echo "  [$KERNEL/np=$RANKS] $*" >&2 || true; }

# --- config -----------------------------------------------------------------
# The rank->node map is built from the config, so the node count must match the
# rank count. Generate one rather than requiring a checked-in file per P.
if [[ -z "$CONFIG" ]]; then
    CONFIG="$WORKDIR/config_${RANKS}.json"
    {
        echo '{'
        echo '  "cluster": {'
        echo "    \"world_size\": $RANKS,"
        printf '    "node_ids": ['
        for ((i = 0; i < RANKS; ++i)); do
            printf '"node%d"' "$i"
            [[ $i -lt $((RANKS - 1)) ]] && printf ', '
        done
        echo ']'
        echo '  },'
        echo '  "nodes": {'
        for ((i = 0; i < RANKS; ++i)); do
            printf '    "node%d": {"cpu_arch": "x86_64", "gpus": []}' "$i"
            [[ $i -lt $((RANKS - 1)) ]] && printf ','
            echo
        done
        echo '  }'
        echo '}'
    } > "$CONFIG"
    say "generated config with $RANKS nodes"
fi

# Repeated measurements of one configuration differ only in the timing, so the
# pipeline (kernels.py, dhir-opt, mlir-translate, llc, mpicxx) is worth running
# once.  The stamp records what the cached binary was built for; anything else
# rebuilds.
STAMP="$WORKDIR/build.stamp"
WANT=$( {
    printf '%s\n' "$KERNEL" "$RANKS" "$DIMS" "$SIZE" "$DHIR_MPI_IMPL" "$DHIR_LDFLAGS" "$OMP_LIBDIR" "$OMPI_CXX" "$MPICH_CXX"
    sha256sum "$CONFIG" "$SRC" "$DRIVER" "$RUNTIME" "$DHIR_OPT" "$BENCH/kernels.py" \
        "$BENCH/dhir_bench.h" "${BASH_SOURCE[0]}" "$MLIR_TRANSLATE" "$LLC" "$(command -v "$MPICXX")"
} | sha256sum)
if [[ $REUSE -eq 1 && -x "$WORKDIR/bench" && -f "$STAMP" ]] \
   && [[ "$(cat "$STAMP")" == "$WANT" ]] \
   && [[ "$WORKDIR/bench" -nt "$DHIR_OPT" && "$WORKDIR/bench" -nt "$SRC" ]]; then
    say "reusing build in $WORKDIR"
    SKIP_BUILD=1
else
    SKIP_BUILD=0
fi

if [[ $SKIP_BUILD -eq 0 ]]; then
# --- sizes & specialization ---
# Parsed from the .mlir, or specialized dynamically if --dims/--size is passed.
say "extracting sizes"
DIMS_ARGS=()
if [[ -n "$SIZE" ]]; then
    DIMS_ARGS+=(--size "$SIZE")
elif [[ -n "$DIMS" ]]; then
    DIMS_ARGS+=(--dims "$DIMS")
fi

python3 "$BENCH/kernels.py" "$KERNEL" "${DIMS_ARGS[@]}" \
        --emit-mlir "$WORKDIR/raw_in.mlir" \
        --header "$WORKDIR/bench_sizes.h" --print >&2

# --- compile ---
say "dhir-opt"
"$DHIR_OPT" --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge \
            --dhir-to-mpi --lower-to-llvm \
            "$WORKDIR/raw_in.mlir" "$CONFIG" "--mpi-impl=$DHIR_MPI_IMPL" > "$WORKDIR/llvm.mlir" 2> "$WORKDIR/opt.log" || {
    echo "FAIL $KERNEL np=$RANKS: dhir-opt failed" >&2
    tail -20 "$WORKDIR/opt.log" >&2
    exit 1
}

say "mlir-translate"
"$MLIR_TRANSLATE" --mlir-to-llvmir "$WORKDIR/llvm.mlir" > "$WORKDIR/kernel.ll" 2> "$WORKDIR/translate.log" || {
    echo "FAIL $KERNEL np=$RANKS: mlir-translate failed" >&2
    tail -20 "$WORKDIR/translate.log" >&2
    exit 1
}

say "llc"
"$LLC" -O3 -relocation-model=pic -filetype=obj "$WORKDIR/kernel.ll" -o "$WORKDIR/kernel.o" \
    2> "$WORKDIR/llc.log" || {
    echo "FAIL $KERNEL np=$RANKS: llc failed" >&2
    tail -20 "$WORKDIR/llc.log" >&2
    exit 1
}

say "link"
"$MPICXX" -O2 -I"$WORKDIR" -I"$BENCH" \
       "$DRIVER" "$WORKDIR/kernel.o" -L"$OMP_LIBDIR" "$RUNTIME" "${bench_ld_flags[@]}" -o "$WORKDIR/bench" \
       2> "$WORKDIR/link.log" || {
    echo "FAIL $KERNEL np=$RANKS: link failed" >&2
    tail -20 "$WORKDIR/link.log" >&2
    exit 1
}

printf '%s' "$WANT" > "$STAMP"
fi   # SKIP_BUILD

say "mpirun -np $RANKS"
[[ $KEEP -eq 0 ]] || echo "  intermediates: $WORKDIR" >&2
run_benchmark_driver "$KERNEL" "$RANKS" "$WORKDIR"
