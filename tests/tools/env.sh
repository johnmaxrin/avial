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
export OMPI_CC=${OMPI_CC:-clang}
export OMPI_CXX=${OMPI_CXX:-clang++}

# Step 1: mlir-opt. Your flag, plus out-params so a torch-returned tensor becomes a trailing memref argument
# (easy to call from C). Delete --buffer-results-to-out-params if dhir-opt can't handle the memref.copy it adds.
DHIR_BUFFERIZE_FLAGS=${DHIR_BUFFERIZE_FLAGS:-"--one-shot-bufferize=bufferize-function-boundaries --buffer-results-to-out-params=modify-public-functions=true"}

# Step 2: dhir-opt (the config json is passed as its 2nd positional arg by the script).
DHIR_PIPELINE=${DHIR_PIPELINE:-"--std-to-dhir --affine-to-dhir --linalg-to-dhir --lower-converge --lower-replicate --dhir-to-mpi --lower-to-llvm"}
DHIR_CONFIG=${DHIR_CONFIG:-$TESTS_DIR/configs/system_config_4_cpu.json}

# Lines deleted from the lowered (LLVM-dialect) MLIR so the *driver* owns MPI lifecycle.
DHIR_STRIP_MPI_REGEX=${DHIR_STRIP_MPI_REGEX:-'llvm\.call @MPI_(Init|Init_thread|Finalize)\('}

# Link flags, same as the manual flow.
DHIR_LDFLAGS=${DHIR_LDFLAGS:-"-fopenmp -L$BUILD_DIR -ldhir_runtime -lhwloc -lm"}
DHIR_MPIRUN_FLAGS=${DHIR_MPIRUN_FLAGS:---oversubscribe}   # root in CI also needs OMPI_ALLOW_RUN_AS_ROOT=1 + _CONFIRM=1

die() { echo "error: $*" >&2; exit 2; }
