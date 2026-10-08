#!/usr/bin/env bash
# usage: build_and_run_mpi.sh kernel.mlir --driver driver.c [--np N] [-- args passed to the driver]
# lower kernel -> link with driver + libdhir_runtime -> mpirun. The driver owns MPI_Init/Finalize.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/env.sh"

mlir=$(realpath "$1"); shift
driver=""; np=4
while [[ $# -gt 0 ]]; do
  case $1 in
    --driver) driver=$(realpath "$2"); shift 2;;
    --np) np=$2; shift 2;;
    --) shift; break;;
    *) die "unknown arg $1";;
  esac
done
[[ -n $driver ]] || die "--driver required"
export DHIR_CONFIG="$TESTS_DIR/configs/system_config_${np}_cpu.json"
[[ -f $DHIR_CONFIG ]] || die "no $DHIR_CONFIG for np=$np"

work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
bash "$here/lower_linalg_to_llvmir.sh" "$mlir" "$work/kernel.ll"
"$MPICC" -g -I"$here" -c "$driver" -o "$work/driver.o"          # driver is plain C
"$MPICXX" -g "$work/driver.o" "$work/kernel.ll" $DHIR_LDFLAGS -o "$work/prog"

# Run from the build dir like the manual flow does (in case the runtime reads a file relative to cwd).
cd "$BUILD_DIR"
"$MPIRUN" $DHIR_MPIRUN_FLAGS -np "$np" "$work/prog" "$@"
