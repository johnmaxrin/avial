# Sourced by the other scripts in this directory. Every knob can be overridden by an env var,
# except that build_and_run_mpi.sh sets DHIR_CONFIG per test from --config/--np.
TESTS_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
REPO_DIR=$(cd "$TESTS_DIR/.." && pwd)
BUILD_DIR=${DHIR_BUILD_DIR:-$REPO_DIR/build}

DHIR_OPT=${DHIR_OPT:-$BUILD_DIR/bin/dhir-opt}
# The LLVM tools come from the LLVM and MLIR that dhir-opt was built against (MLIR_DIR and LLVM_DIR in the build's
# CMake cache, <prefix>/lib/cmake/{mlir,llvm}), and only then from PATH: mlir-translate must read the LLVM dialect
# this dhir-opt writes, clang must read the LLVM IR that mlir-translate writes, and libmlir_c_runner_utils must be
# of the same release. DHIR_LLVM_BIN_DIRS (a colon-separated list) overrides the directories searched first.
if [[ -z ${DHIR_LLVM_BIN_DIRS+set} ]]; then
  DHIR_LLVM_BIN_DIRS=""
  if [[ -f $BUILD_DIR/CMakeCache.txt ]]; then
    for var in MLIR_DIR LLVM_DIR; do
      cmake_dir=$(sed -n "s/^$var:[A-Z]*=//p" "$BUILD_DIR/CMakeCache.txt" | head -1)
      if [[ -n $cmake_dir && -d $cmake_dir/../../../bin ]]; then
        DHIR_LLVM_BIN_DIRS+="${DHIR_LLVM_BIN_DIRS:+:}$(cd -P "$cmake_dir/../../../bin" && pwd)"
      fi
    done
  fi
fi
# The first of the names given found in DHIR_LLVM_BIN_DIRS, else on PATH; prints nothing if none is found.
dh_llvm_tool() {
  local dir name dirs
  IFS=: read -ra dirs <<< "$DHIR_LLVM_BIN_DIRS"
  for dir in "${dirs[@]}"; do
    for name in "$@"; do
      if [[ -n $dir && -x $dir/$name ]]; then
        echo "$dir/$name"
        return 0
      fi
    done
  done
  for name in "$@"; do
    command -v "$name" && return 0
  done
  return 0
}
MLIR_TRANSLATE=${MLIR_TRANSLATE:-$(dh_llvm_tool mlir-translate mlir-translate-23)}
MLIR_TRANSLATE=${MLIR_TRANSLATE:-mlir-translate}
MPICC=${MPICC:-mpicc}
MPICXX=${MPICXX:-mpicxx}
MPIRUN=${MPIRUN:-mpirun}
# The MPI ABI dhir-opt lowers for (--mpi-impl), detected from mpirun. Without a recognised mpirun (compile-only
# runs) it defaults to openmpi. Exported so the scripts this one's callers start reuse it instead of detecting again
# (detection may launch an MPI process).
export DHIR_MPI_IMPL=${DHIR_MPI_IMPL:-$(MPIRUN=$MPIRUN bash "$TESTS_DIR/tools/mpi_impl.sh" || echo openmpi)}
# The compiler wrappers must use clang: the lowered kernel is linked in as LLVM IR.
DHIR_CLANG=$(dh_llvm_tool clang clang-23)
DHIR_CLANG=${DHIR_CLANG:-clang}
DHIR_CLANGXX=$(dh_llvm_tool clang++ clang++-23)
DHIR_CLANGXX=${DHIR_CLANGXX:-clang++}
export OMPI_CC=${OMPI_CC:-$DHIR_CLANG} OMPI_CXX=${OMPI_CXX:-$DHIR_CLANGXX}
export MPICH_CC=${MPICH_CC:-$DHIR_CLANG} MPICH_CXX=${MPICH_CXX:-$DHIR_CLANGXX}
# Tests run several ranks, each with these threads, on a few cores: threads that
# spin while they wait for work would take the cores other ranks need.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export OMP_WAIT_POLICY=${OMP_WAIT_POLICY:-passive}

LLVM_CONFIG=${LLVM_CONFIG:-$(dh_llvm_tool llvm-config llvm-config-23)}
LLVM_LIB_DIR=""
if [[ -n $LLVM_CONFIG ]]; then
  LLVM_LIB_DIR=$("$LLVM_CONFIG" --libdir)
fi
# A clang of another release than the build's LLVM cannot read the kernel's LLVM IR, and says only that a line of
# kernel.ll is wrong. Check, when clang does not come from the build's LLVM (its install may have no clang).
if [[ -n $DHIR_LLVM_BIN_DIRS && -n $LLVM_CONFIG && ":$DHIR_LLVM_BIN_DIRS:" != *":$(dirname "$DHIR_CLANG"):"* ]]; then
  llvm_major=$("$LLVM_CONFIG" --version 2> /dev/null | cut -d. -f1)
  clang_major=$("$DHIR_CLANG" --version 2> /dev/null | sed -n 's/.*clang version \([0-9]*\).*/\1/p' | head -1)
  if [[ -n $llvm_major && -n $clang_major && $llvm_major != "$clang_major" ]]; then
    echo "warning: $DHIR_CLANG is clang $clang_major, but dhir-opt was built against LLVM $llvm_major" \
      "($LLVM_CONFIG): it may not read the kernel's LLVM IR. Put LLVM $llvm_major's clang first on PATH." >&2
  fi
fi

# Step 1: dhir-opt bufferization: trailing memref out-params for C drivers, buffers freed.
DHIR_BUFFERIZE_FLAGS=${DHIR_BUFFERIZE_FLAGS:-"--dhir-bufferize"}
# An override written for the old mlir-opt step still bufferizes, but frees nothing.
if [[ $DHIR_BUFFERIZE_FLAGS != *dhir-bufferize* && $DHIR_BUFFERIZE_FLAGS != *buffer-deallocation* ]]; then
  echo "warning: DHIR_BUFFERIZE_FLAGS ($DHIR_BUFFERIZE_FLAGS) does not run dhir-bufferize; buffers will not be freed" >&2
fi

# Step 2: dhir-opt flags (dhir-opt fixes the pass order; flag order doesn't matter).
# The generated code does not call MPI_Init (dhir-opt's default): C drivers manage the MPI lifecycle.
# DHIR_TASK_PARALLEL_MIN_WORK, if set and not empty: the least work of a loop nest that runs on several OpenMP threads
# (0: every nest; unset: dhir-opt's default). DHIR_DISTRIBUTE_MIN_WORK, likewise: the work that takes as long as one
# message (0: every op that can be split over the nodes is). A DHIR_PIPELINE from the environment is taken as it is.
DHIR_PIPELINE=${DHIR_PIPELINE:-"--mpi-impl=$DHIR_MPI_IMPL --linalg-to-dhir --std-to-dhir --dhir-to-mpi --lower-to-llvm${DHIR_TASK_PARALLEL_MIN_WORK:+ --task-parallel-min-work=$DHIR_TASK_PARALLEL_MIN_WORK}${DHIR_DISTRIBUTE_MIN_WORK:+ --distribute-min-work=$DHIR_DISTRIBUTE_MIN_WORK}"}
DHIR_CONFIG=${DHIR_CONFIG:-$TESTS_DIR/configs/system_config_4_cpu.json}

# The sanitizers the build's libraries were compiled with (DHIR_SANITIZERS in its CMake cache), for the programs that
# link them.
DHIR_SANITIZER_FLAGS=""
if [[ -f $BUILD_DIR/CMakeCache.txt ]]; then
  DHIR_SANITIZER_FLAGS=$(sed -n 's/^DHIR_SANITIZERS:[A-Z]*=\(..*\)/-fsanitize=\1/p' "$BUILD_DIR/CMakeCache.txt" | tr ';' ',')
fi

# Link flags for driver + runtime + MLIR memrefCopy runtime support.
DHIR_LDFLAGS=${DHIR_LDFLAGS:-"$DHIR_SANITIZER_FLAGS -fopenmp -L$BUILD_DIR ${LLVM_LIB_DIR:+-L$LLVM_LIB_DIR} -ldhir_runtime -lmlir_c_runner_utils -lhwloc -lm"}
# Compiler flags for the kernel: build_and_run_mpi.sh passes them to the mpicxx command that compiles kernel.ll and
# links the program. For an unoptimized kernel, set -O0. A value that is set but empty means no flags, which for clang
# is -O0 too (lit.cfg.py takes an empty value as unset).
DHIR_KERNEL_OPT=${DHIR_KERNEL_OPT--O2}
# Added by build_and_run_mpi.sh --gpu: MLIR's CUDA runtime wrappers and the CUDA driver library (set it to where
# they are, e.g. "-L/opt/mgpu -Wl,-rpath,/opt/mgpu -lmlir_cuda_runtime -L/usr/lib64-nvidia -lcuda").
DHIR_GPU_LDFLAGS=${DHIR_GPU_LDFLAGS:-"-lmlir_cuda_runtime -lcuda"}
# Added by build_and_run_mpi.sh --gpu and --mock-gpu, ahead of the GPU runtime: libdhir_gpu loads GPU modules on first
# use, so that ranks on CPU nodes never call into CUDA (libs/dhirGpu.c), keeps data on the GPU between tasks, and
# reports copies and synchronizations to the profiler (libs/dhirGpuMemory.c).
DHIR_GPU_WRAP_FLAGS="-ldhir_gpu -Wl,--wrap=mgpuModuleLoad,--wrap=mgpuModuleLoadJIT,--wrap=mgpuModuleGetFunction,--wrap=mgpuModuleUnload,--wrap=mgpuMemcpy,--wrap=mgpuStreamCreate,--wrap=mgpuStreamDestroy,--wrap=mgpuStreamSynchronize"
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
