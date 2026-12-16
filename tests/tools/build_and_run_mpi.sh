#!/usr/bin/env bash
# Usage: build_and_run_mpi.sh kernel.mlir --driver driver.c [--np N] [--config path.json] [--expect-fail]
#                             [--profile] [--build-only PROG] [-- driver-args...]
# --profile (or DHIR_PROFILE=1): link the PMPI profiler libdhir_profile (libs/dhirProfile.h) ahead of the MPI
# libraries, so the driver's dh_bench_end / dhir_prof_report print per-rank MPI counts and times.
# --build-only PROG: build the program for --np/--config, copy it to PROG, and do not run it.
# --expect-fail: the program must build, then fail when run (e.g. a run-time check aborts). The script succeeds
# only if it does; output is passed through for FileCheck.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/env.sh"

mlir=$(realpath "$1"); shift
driver=""; np=4; cfg=""; expect_fail=0; profile=${DHIR_PROFILE:-0}; build_only=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --driver) driver=$(realpath "$2"); shift 2;;
    --np) np=$2; shift 2;;
    --config) cfg=$(realpath "$2"); shift 2;;
    --expect-fail) expect_fail=1; shift;;
    --profile) profile=1; shift;;
    --build-only) build_only=$(realpath -m "$2"); shift 2;;
    --) shift; break;;
    *) die "unknown arg $1";;
  esac
done
[[ -n $driver ]] || die "--driver required"
export DHIR_CONFIG="${cfg:-$TESTS_DIR/configs/system_config_${np}_cpu.json}"
[[ -f $DHIR_CONFIG ]] || die "no $DHIR_CONFIG for np=$np"

dh_init_work mpi "$(basename "$mlir" .mlir)"
read -ra ld_flags <<< "$DHIR_LDFLAGS"
if [[ $profile == 1 ]]; then
  [[ -f $BUILD_DIR/libdhir_profile.a ]] || die "no $BUILD_DIR/libdhir_profile.a: build target dhir_profile"
  # Whole archive: the driver refers to the profiler only weakly, which would not pull it out of the archive.
  # The MPI compiler wrapper adds the MPI libraries after these flags, so the wrappers take precedence.
  ld_flags=(-Wl,--whole-archive "$BUILD_DIR/libdhir_profile.a" -Wl,--no-whole-archive "${ld_flags[@]}")
fi
read -ra mpirun_flags <<< "$DHIR_MPIRUN_FLAGS"

bash "$here/lower_linalg_to_llvmir.sh" "$mlir" "$DHIR_WORK/kernel.ll"
"$MPICC" -g -I"$here" -c "$driver" -o "$DHIR_WORK/driver.o"
"$MPICXX" -g "$DHIR_WORK/driver.o" "$DHIR_WORK/kernel.ll" "${ld_flags[@]}" -o "$DHIR_WORK/prog"
if [[ -n $build_only ]]; then
  cp "$DHIR_WORK/prog" "$build_only"
  exit 0
fi

cd "$DHIR_WORK"
if [[ $expect_fail == 1 ]]; then
  # When a rank aborts, the launcher may tear the job down before it forwards what the ranks wrote: MPICH 4.3's
  # Hydra drops all of it in about half the runs. So each rank appends its stderr to a file itself, and the
  # file is printed once mpirun returns.
  errlog="$DHIR_WORK/ranks.stderr"
  : > "$errlog"
  status=0
  "$MPIRUN" "${mpirun_flags[@]}" -np "$np" "$(command -v bash)" -c 'exec "$@" 2>> "$0"' "$errlog" \
    "$DHIR_WORK/prog" "$@" || status=$?
  cat "$errlog" >&2
  [[ $status -ne 0 ]] || die "expected the program to fail, but it succeeded"
  exit 0
fi
"$MPIRUN" "${mpirun_flags[@]}" -np "$np" "$DHIR_WORK/prog" "$@"
