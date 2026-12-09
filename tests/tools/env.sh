# Sourced by the other scripts in this directory. Every knob can be overridden by an env var.
TESTS_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
REPO_DIR=$(cd "$TESTS_DIR/.." && pwd)
BUILD_DIR=${DHIR_BUILD_DIR:-$REPO_DIR/build}

DHIR_OPT=${DHIR_OPT:-$BUILD_DIR/bin/dhir-opt}
MLIR_OPT=${MLIR_OPT:-mlir-opt}
MLIR_TRANSLATE=${MLIR_TRANSLATE:-mlir-translate}
MPICC=${MPICC:-mpicc}
MPICXX=${MPICXX:-mpicxx}
MPIRUN=${MPIRUN:-mpirun}
export OMPI_CC=${OMPI_CC:-$(command -v clang || command -v clang-23 || echo clang)}
export OMPI_CXX=${OMPI_CXX:-$(command -v clang++ || command -v clang++-23 || echo clang++)}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}

LLVM_CONFIG=${LLVM_CONFIG:-$(command -v llvm-config || command -v llvm-config-23 || true)}
LLVM_LIB_DIR=""
if [[ -n $LLVM_CONFIG ]]; then
  LLVM_LIB_DIR=$("$LLVM_CONFIG" --libdir)
fi

# Step 1: mlir-opt bufferization with trailing memref out-params for C drivers.
DHIR_BUFFERIZE_FLAGS=${DHIR_BUFFERIZE_FLAGS:-"--one-shot-bufferize=bufferize-function-boundaries --buffer-results-to-out-params=modify-public-functions=true"}

# Step 2: dhir-opt lowering pipeline, listed in the order dhir-opt runs it (flag order is ignored).
# --skip-mpi-init omits MPI_Init so C drivers manage the MPI lifecycle.
DHIR_PIPELINE=${DHIR_PIPELINE:-"--mpi-impl=openmpi --linalg-to-dhir --std-to-dhir --dhir-to-mpi --skip-mpi-init --lower-to-llvm"}
DHIR_CONFIG=${DHIR_CONFIG:-$TESTS_DIR/configs/system_config_4_cpu.json}

# Link flags for driver + runtime + MLIR memrefCopy runtime support.
DHIR_LDFLAGS=${DHIR_LDFLAGS:-"-fopenmp -L$BUILD_DIR ${LLVM_LIB_DIR:+-L$LLVM_LIB_DIR} -ldhir_runtime -lmlir_c_runner_utils -lhwloc -lm"}
DHIR_MPIRUN_FLAGS=${DHIR_MPIRUN_FLAGS:---oversubscribe}   # root in CI also needs OMPI_ALLOW_RUN_AS_ROOT=1 + _CONFIRM=1

die() { echo "error: $*" >&2; exit 2; }

dh_init_work() {
  local kind=$1 name=${2:-test}
  DHIR_WORK=$(mktemp -d)
  DHIR_FAIL_TAG="failed_${kind}_${name}_$$"
  trap 'dh_cleanup_work $?' EXIT
}

dh_cleanup_work() {
  local rc=$1
  if [[ ${DHIR_KEEP_WORK:-0} == 1 ]]; then
    echo "kept ${DHIR_FAIL_TAG#failed_} work dir: $DHIR_WORK" >&2
    return
  fi
  if [[ $rc -ne 0 && -n ${DHIR_TEST_OUTPUT:-} ]]; then
    local dest="$DHIR_TEST_OUTPUT/$DHIR_FAIL_TAG"
    mkdir -p "$dest"
    cp -a "$DHIR_WORK"/. "$dest"/ 2>/dev/null || true
    echo "saved failed artifacts to: $dest" >&2
  fi
  rm -rf "$DHIR_WORK"
}
