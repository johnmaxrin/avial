# Common reference build and native driver for Rodinia and Parboil.
source "$SCRIPT_DIR/../bench/env.sh"
CONFIG="${CONFIG:-}"
DRIVERS="$SCRIPT_DIR/drivers"
REFS="$DRIVERS/ref"

usage() {
    cat >&2 <<EOF
usage: $(basename "$0") <kernel|all> [ranks] [--keep] [--verbose] [--workdir DIR]
EOF
    exit 2
}

[[ $# -ge 1 ]] || usage
TARGET="$1"; shift
RANKS=1
if [[ ${1:-} =~ ^[1-9][0-9]*$ ]]; then RANKS=$1; shift; fi
[[ $TARGET =~ ^[[:alnum:]_]+$ ]] || die "invalid kernel name"

WORKDIR=""; KEEP=0; VERBOSE=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --workdir) WORKDIR="$2"; shift 2 ;;
        --keep)    KEEP=1; shift ;;
        --verbose) VERBOSE=1; shift ;;
        *) echo "unknown option: $1" >&2; usage ;;
    esac
done

say() { [[ $VERBOSE -eq 1 ]] && echo "  [$1] ${*:2}" >&2 || true; }

run_kernel() {
    local KERNEL="$1"
    local P="$RANKS"
    local K_WORKDIR="$WORKDIR"
    local CLEANUP=0

    if [[ -z "$K_WORKDIR" ]]; then
        K_WORKDIR="$(mktemp -d /tmp/${SUITE}_bench_${KERNEL}_XXXXXX)"
        CLEANUP=1
    fi
    mkdir -p "$K_WORKDIR"

    local SRC="$SCRIPT_DIR/${KERNEL}.mlir"
    local DRIVER="$DRIVERS/${KERNEL}_main.cc"
    local REF_C="$REFS/ref_${KERNEL}.c"
    local REF_CPP="$REFS/ref_${KERNEL}.cpp"

    [[ -f "$SRC" ]] || { echo "FAIL $KERNEL: missing MLIR source: $SRC" >&2; return 1; }
    [[ -f "$DRIVER" ]] || { echo "FAIL $KERNEL: missing driver: $DRIVER" >&2; return 1; }

    # 1. Compile reference object file from the suite reference source
    say "$KERNEL" "compiling reference object"
    if [[ -f "$REF_C" ]]; then
        gcc -O3 -c "$REF_C" -o "$K_WORKDIR/ref_${KERNEL}.o" 2>"$K_WORKDIR/ref_comp.log" || {
            echo "FAIL $KERNEL: reference C compilation failed" >&2
            cat "$K_WORKDIR/ref_comp.log" >&2
            return 1
        }
    elif [[ -f "$REF_CPP" ]]; then
        g++ -O3 -c "$REF_CPP" -o "$K_WORKDIR/ref_${KERNEL}.o" 2>"$K_WORKDIR/ref_comp.log" || {
            echo "FAIL $KERNEL: reference C++ compilation failed" >&2
            cat "$K_WORKDIR/ref_comp.log" >&2
            return 1
        }
    else
        echo "FAIL $KERNEL: missing reference source in $REFS (ref_${KERNEL}.c or .cpp)" >&2
        return 1
    fi

    # 2. Lower MLIR using dhir-opt
    say "$KERNEL" "dhir-opt lowering"
    local K_CONFIG="$CONFIG"
    if [[ -z "$CONFIG" ]]; then
        K_CONFIG="$TESTS_DIR/configs/system_config_${P}_cpu.json"
    fi
    if [[ -z "$CONFIG" && ! -f "$K_CONFIG" ]]; then
        K_CONFIG="$K_WORKDIR/config_${P}.json"
        {
            echo '{'
            echo '  "cluster": {'
            echo "    \"world_size\": $P,"
            printf '    "node_ids": ['
            for ((i=0; i<P; i++)); do
                [[ $i -gt 0 ]] && printf ', '
                printf '"node%d"' "$i"
            done
            echo ']'
            echo '  },'
            echo '  "nodes": {'
            for ((i=0; i<P; i++)); do
                [[ $i -gt 0 ]] && echo ','
                printf '    "node%d": {"cpu_arch": "x86_64", "gpus": [], "cost": 1.0, "bandwidth": 1.0}' "$i"
            done
            echo
            echo '  }'
            echo '}'
        } > "$K_CONFIG"
    fi

    "$DHIR_OPT" --affine-to-dhir --std-to-dhir --lower-replicate --lower-converge \
                --dhir-to-mpi --lower-to-llvm \
                "$SRC" "$K_CONFIG" "--mpi-impl=$DHIR_MPI_IMPL" > "$K_WORKDIR/llvm.mlir" 2> "$K_WORKDIR/opt.log" || {
        echo "FAIL $KERNEL: dhir-opt failed" >&2
        cat "$K_WORKDIR/opt.log" >&2
        return 1
    }

    say "$KERNEL" "mlir-translate"
    "$MLIR_TRANSLATE" --mlir-to-llvmir "$K_WORKDIR/llvm.mlir" > "$K_WORKDIR/kernel.ll" 2>"$K_WORKDIR/translate.log" || {
        echo "FAIL $KERNEL: mlir-translate failed" >&2
        cat "$K_WORKDIR/translate.log" >&2
        return 1
    }

    say "$KERNEL" "llc"
    "$LLC" -O3 -relocation-model=pic -filetype=obj "$K_WORKDIR/kernel.ll" -o "$K_WORKDIR/kernel.o" 2>"$K_WORKDIR/llc.log" || {
        echo "FAIL $KERNEL: llc failed" >&2
        cat "$K_WORKDIR/llc.log" >&2
        return 1
    }

    # 3. Link driver + kernel.o + ref_<kernel>.o
    say "$KERNEL" "link"
    "$MPICXX" -O2 -I"$K_WORKDIR" -I"$DRIVERS" \
        "$DRIVER" "$K_WORKDIR/kernel.o" "$K_WORKDIR/ref_${KERNEL}.o" "$RUNTIME" \
        -L"$OMP_LIBDIR" "${bench_ld_flags[@]}" -o "$K_WORKDIR/bench" 2>"$K_WORKDIR/link.log" || {
        echo "FAIL $KERNEL: link failed" >&2
        cat "$K_WORKDIR/link.log" >&2
        return 1
    }

    # 4. Run through mpirun
    say "$KERNEL" "mpirun -np $P"
    [[ $KEEP -eq 0 ]] || echo "  intermediates: $K_WORKDIR" >&2
    run_benchmark_driver "$KERNEL" "$P" "$K_WORKDIR" || return 1
    if [[ $CLEANUP -eq 1 && $KEEP -eq 0 ]]; then
        rm -rf "$K_WORKDIR"
    fi
    return 0
}

if [[ "$TARGET" == "all" ]]; then
    FAILED=0
    PASSED=0
    echo "================================================================================"
    echo "Running $SUITE Benchmark Verification Suite (${#ALL_KERNELS[@]} kernels, ranks=$RANKS)"
    echo "================================================================================"
    for k in "${ALL_KERNELS[@]}"; do
        if run_kernel "$k"; then
            PASSED=$((PASSED + 1))
        else
            FAILED=$((FAILED + 1))
        fi
    done
    echo "================================================================================"
    echo "SUMMARY: Passed: $PASSED / Total: ${#ALL_KERNELS[@]} (Failed: $FAILED)"
    echo "================================================================================"
    [[ $FAILED -eq 0 ]] || exit 1
else
    run_kernel "$TARGET"
fi
