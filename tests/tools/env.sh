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

# Step 2: dhir-opt flags, in the order it runs them.
# --skip-mpi-init omits MPI_Init so C drivers manage the MPI lifecycle.
DHIR_PIPELINE=${DHIR_PIPELINE:-"--mpi-impl=openmpi --linalg-to-dhir --std-to-dhir --dhir-to-mpi --skip-mpi-init --lower-to-llvm"}
DHIR_CONFIG=${DHIR_CONFIG:-$TESTS_DIR/configs/system_config_4_cpu.json}

# Link flags for driver + runtime + MLIR memrefCopy runtime support.
DHIR_LDFLAGS=${DHIR_LDFLAGS:-"-fopenmp -L$BUILD_DIR ${LLVM_LIB_DIR:+-L$LLVM_LIB_DIR} -ldhir_runtime -lmlir_c_runner_utils -lhwloc -lm"}
DHIR_MPIRUN_FLAGS=${DHIR_MPIRUN_FLAGS:---oversubscribe}   # root in CI also needs OMPI_ALLOW_RUN_AS_ROOT=1 + _CONFIRM=1

die() { echo "error: $*" >&2; exit 2; }

# Per-test work dirs go under the lit output dir; kept only on failure.
dh_init_work() {
  local root=${DHIR_TEST_OUTPUT:-$BUILD_DIR/lit_output}/work
  mkdir -p "$root"
  DHIR_WORK=$(mktemp -d "$root/$1_${2:-test}.XXXXXX")
  trap 'dh_cleanup_work $?' EXIT
}

dh_cleanup_work() {
  if [[ $1 -ne 0 || ${DHIR_KEEP_WORK:-0} == 1 ]]; then
    echo "kept work dir: $DHIR_WORK" >&2
  else
    rm -rf "$DHIR_WORK"
  fi
}
