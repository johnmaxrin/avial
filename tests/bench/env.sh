# Shared by the CPU benchmark drivers. Keep an explicit empty launcher flag
# list and use the build's LLVM tools and MPI wrappers.
default_binding=0
[[ -v DHIR_MPIRUN_FLAGS ]] || default_binding=1
source "$(dirname "${BASH_SOURCE[0]}")/../tools/env.sh"
if [[ ${DHIR_EXPECT_MPI_IMPL:-$DHIR_MPI_IMPL} != "$DHIR_MPI_IMPL" ]]; then
    die "expected $DHIR_EXPECT_MPI_IMPL but detected $DHIR_MPI_IMPL"
fi
if [[ $default_binding == 1 && $DHIR_MPI_IMPL == openmpi ]]; then
    DHIR_MPIRUN_FLAGS+=" --bind-to none"
fi
RUNTIME=${RUNTIME:-$BUILD_DIR/libdhir_runtime.a}
LLC=${LLC:-$(dh_llvm_tool llc llc-23)}
[[ -n $LLC ]] || die "no llc in the selected LLVM installation"
OMP_LIBDIR=${DHIR_OMP_LIBDIR:-$(dirname "$("$DHIR_CLANGXX" -print-file-name=libomp.so)")}
read -ra bench_ld_flags <<< "$DHIR_LDFLAGS"
read -ra bench_mpi_flags <<< "$DHIR_MPIRUN_FLAGS"

# Untrusted text or a partial run cannot be counted as a successful row.
run_benchmark_driver() {
    local kernel=$1 ranks=$2 dir=$3 status=0
    local -a results
    LD_LIBRARY_PATH="$OMP_LIBDIR:$LLVM_LIB_DIR:${LD_LIBRARY_PATH:-}" \
        "$MPIRUN" "${bench_mpi_flags[@]}" -np "$ranks" "$dir/bench" \
        > "$dir/run.out" 2> "$dir/run.err" || status=$?
    mapfile -t results < <(grep '^RESULT' "$dir/run.out")
    local pattern="^RESULT kernel=$kernel ranks=$ranks seconds=[0-9]+[.][0-9]+ status=PASS errors=0$"
    if [[ $status != 0 || ${#results[@]} != 1 || ! ${results[0]} =~ $pattern ]]; then
        echo "FAIL $kernel np=$ranks: exit $status, expected one successful RESULT" >&2
        head -20 "$dir/run.out" >&2
        tail -20 "$dir/run.err" >&2
        return 1
    fi
    printf '%s\n' "${results[0]}"
}
