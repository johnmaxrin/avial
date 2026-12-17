# Sourced by the other scripts in this directory. Every knob can be overridden by an env var,
# except that build_and_run_mpi.sh sets DHIR_CONFIG per test from --config/--np.
TESTS_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
REPO_DIR=$(cd "$TESTS_DIR/.." && pwd)
BUILD_DIR=${DHIR_BUILD_DIR:-$REPO_DIR/build}

DHIR_OPT=${DHIR_OPT:-$BUILD_DIR/bin/dhir-opt}
MLIR_TRANSLATE=${MLIR_TRANSLATE:-mlir-translate}
MPICC=${MPICC:-mpicc}
MPICXX=${MPICXX:-mpicxx}
MPIRUN=${MPIRUN:-mpirun}
# The MPI ABI dhir-opt lowers for (--mpi-impl), detected from mpirun. Without a recognised mpirun (compile-only
# runs) it defaults to openmpi. Exported so the scripts this one's callers start reuse it instead of detecting again
# (detection may launch an MPI process).
export DHIR_MPI_IMPL=${DHIR_MPI_IMPL:-$(MPIRUN=$MPIRUN bash "$TESTS_DIR/tools/mpi_impl.sh" || echo openmpi)}
# The compiler wrappers must use clang: the lowered kernel is linked in as LLVM IR.
DHIR_CLANG=$(command -v clang || command -v clang-23 || echo clang)
DHIR_CLANGXX=$(command -v clang++ || command -v clang++-23 || echo clang++)
export OMPI_CC=${OMPI_CC:-$DHIR_CLANG} OMPI_CXX=${OMPI_CXX:-$DHIR_CLANGXX}
export MPICH_CC=${MPICH_CC:-$DHIR_CLANG} MPICH_CXX=${MPICH_CXX:-$DHIR_CLANGXX}
# Tests run several ranks, each with these threads, on a few cores: threads that
# spin while they wait for work would take the cores other ranks need.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export OMP_WAIT_POLICY=${OMP_WAIT_POLICY:-passive}

LLVM_CONFIG=${LLVM_CONFIG:-$(command -v llvm-config || command -v llvm-config-23 || true)}
LLVM_LIB_DIR=""
if [[ -n $LLVM_CONFIG ]]; then
  LLVM_LIB_DIR=$("$LLVM_CONFIG" --libdir)
fi

# Step 1: dhir-opt bufferization: trailing memref out-params for C drivers, buffers freed.
DHIR_BUFFERIZE_FLAGS=${DHIR_BUFFERIZE_FLAGS:-"--dhir-bufferize"}
# An override written for the old mlir-opt step still bufferizes, but frees nothing.
if [[ $DHIR_BUFFERIZE_FLAGS != *dhir-bufferize* && $DHIR_BUFFERIZE_FLAGS != *buffer-deallocation* ]]; then
  echo "warning: DHIR_BUFFERIZE_FLAGS ($DHIR_BUFFERIZE_FLAGS) does not run dhir-bufferize; buffers will not be freed" >&2
fi

# Step 2: dhir-opt flags (dhir-opt fixes the pass order; flag order doesn't matter).
# The generated code does not call MPI_Init (dhir-opt's default): C drivers manage the MPI lifecycle.
DHIR_PIPELINE=${DHIR_PIPELINE:-"--mpi-impl=$DHIR_MPI_IMPL --linalg-to-dhir --std-to-dhir --dhir-to-mpi --lower-to-llvm"}
DHIR_CONFIG=${DHIR_CONFIG:-$TESTS_DIR/configs/system_config_4_cpu.json}

# Link flags for driver + runtime + MLIR memrefCopy runtime support.
DHIR_LDFLAGS=${DHIR_LDFLAGS:-"-fopenmp -L$BUILD_DIR ${LLVM_LIB_DIR:+-L$LLVM_LIB_DIR} -ldhir_runtime -lmlir_c_runner_utils -lhwloc -lm"}
# Optimization flags for the kernel, e.g. -O2: build_and_run_mpi.sh passes them to the mpicxx command that compiles
# kernel.ll and links the program. Empty by default: the kernel is compiled without optimization.
DHIR_KERNEL_OPT=${DHIR_KERNEL_OPT:-}
# Added by build_and_run_mpi.sh --gpu: MLIR's CUDA runtime wrappers and the CUDA driver library (set it to where
# they are, e.g. "-L/opt/mgpu -Wl,-rpath,/opt/mgpu -lmlir_cuda_runtime -L/usr/lib64-nvidia -lcuda").
DHIR_GPU_LDFLAGS=${DHIR_GPU_LDFLAGS:-"-lmlir_cuda_runtime -lcuda"}
# Added by build_and_run_mpi.sh --gpu and --mock-gpu, ahead of the GPU runtime: libdhir_gpu loads GPU modules on first
# use, so that ranks on CPU nodes never call into CUDA, and reports copies and synchronizations to the profiler
# (libs/dhirGpu.c).
DHIR_GPU_WRAP_FLAGS="-ldhir_gpu -Wl,--wrap=mgpuModuleLoad,--wrap=mgpuModuleLoadJIT,--wrap=mgpuModuleGetFunction,--wrap=mgpuModuleUnload,--wrap=mgpuMemcpy,--wrap=mgpuStreamSynchronize"
# Open MPI refuses more ranks than cores without --oversubscribe; MPICH's Hydra allows it and rejects the flag.
# Running Open MPI as root (e.g. in a container) also needs OMPI_ALLOW_RUN_AS_ROOT=1 and
# OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1.
if [[ $DHIR_MPI_IMPL == openmpi ]]; then
  DHIR_MPIRUN_FLAGS=${DHIR_MPIRUN_FLAGS---oversubscribe}
else
  DHIR_MPIRUN_FLAGS=${DHIR_MPIRUN_FLAGS-}
fi

die() { echo "error: $*" >&2; exit 2; }

# Per-test work dirs go under the lit output dir; kept on failure or with DHIR_KEEP_WORK=1.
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
