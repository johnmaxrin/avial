#!/usr/bin/env bash
# Sets up a Colab GPU runtime for tools/colab/run_gpu_checks.sh (see COLAB.md). Runs on Colab, as root.
#
#   bash setup.sh [--bundle FILE] [--toolchain-only]
#   bash setup.sh --apply FILE.diff
#   bash setup.sh --rebuild
#
# Steps, each logged to $DHIR_COLAB/setup_logs/<step>.log (a failing step prints "SETUP FAILED in step <name>" and
# the end of its log):
#   info        OS, CPUs, nvidia-smi, driver and CUDA versions
#   apt         LLVM/MLIR/clang/libomp 23 from apt.llvm.org for this Ubuntu release, Open MPI, hwloc, ninja, cmake
#   cuda-rt     libmlir_cuda_runtime (MLIR's mgpu* wrappers), which apt.llvm.org does not package: built from
#               CudaRuntimeWrappers.cpp of the release llvm-config reports, against this runtime's CUDA
#   unpack      the bundle (--bundle, else the newest /content/dhir-bundle-*.tar.gz) into $DHIR_COLAB, and the
#               source of the older commit, if the bundle has one (make_bundle.sh --baseline)
#   build       dhir-opt, dhir_runtime, dhir_profile, dhir_gpu, dhir_mock_gpu
#   baseline    the same of the older commit, unless it is built already
#   env         $DHIR_COLAB/colab_env.sh, which run_gpu_checks.sh sources
#   smoke       hwloc sees the GPU; dhir-opt compiles a GPU kernel to PTX with libdevice
# --toolchain-only stops after cuda-rt (no bundle needed yet). --apply patches an unpacked bundle with a diff from
# make_bundle.sh --diff-since, then runs the patched setup.sh with --rebuild: build, baseline, env and smoke only.
#
# DHIR_COLAB (default /content/dhir) is where everything goes. DHIR_COLAB_CACHE, if set (e.g.
# /content/drive/MyDrive/dhir-colab, with Drive mounted), keeps libmlir_cuda_runtime and the build directory between
# runtimes: they are restored from it and saved to it after a build, so a new runtime rebuilds only what changed.
set -Eeuo pipefail
# Bash reads a script as it runs it, and --apply may change this file: run from a copy.
if [[ -z ${DHIR_SETUP_COPY:-} ]]; then
  copy=$(mktemp /tmp/dhir-setup.XXXXXX.sh)
  cp "${BASH_SOURCE[0]}" "$copy"
  DHIR_SETUP_COPY=$copy exec bash "$copy" "$@"
fi
export DEBIAN_FRONTEND=noninteractive
LLVM_VER=23
ROOT=${DHIR_COLAB:-/content/dhir}
CUDA=${CUDA_HOME:-/usr/local/cuda}
MGPU=/opt/mgpu
LOGS=$ROOT/setup_logs
mkdir -p "$ROOT" "$LOGS"

bundle=""; toolchain_only=0; apply=""; rebuild=0
while [[ $# -gt 0 ]]; do
  case $1 in
    --bundle) bundle=$(realpath "$2"); shift 2;;
    --toolchain-only) toolchain_only=1; shift;;
    --apply) apply=$(realpath "$2"); shift 2;;
    --rebuild) rebuild=1; shift;;
    -h|--help) sed -n '2,25p' "$0"; exit 0;;
    *) echo "setup.sh: unknown argument $1" >&2; exit 2;;
  esac
done

STEP=""
fail() {
  echo "SETUP FAILED in step $STEP${1:+: $1}"
  if [[ -s $LOGS/$STEP.log ]]; then
    echo "--- last 40 lines of $LOGS/$STEP.log"
    tail -40 "$LOGS/$STEP.log"
  fi
  exit 1
}
trap 'fail' ERR
step() {
  STEP=$1
  echo "== $STEP: $2"
  : > "$LOGS/$STEP.log"
}
# Runs a command with its output in the step's log.
logged() { "$@" >> "$LOGS/$STEP.log" 2>&1; }

# The source of the bundle's older commit in $ROOT/baseline. BASELINE.diff makes it from the source as it was bundled,
# so this has to come before --apply. A bundle without one ends an earlier bundle's comparison.
unpack_baseline() {
  if [[ ! -f $ROOT/avial/BASELINE.diff ]]; then
    if [[ -f $ROOT/baseline/commit || -f $ROOT/baseline/built ]]; then rm -rf "$ROOT/baseline"; fi
    return 0
  fi
  local commit file
  commit=$(sed -n 's/^baseline=//p' "$ROOT/avial/BUNDLE_INFO")
  for file in commit built; do
    if [[ -f $ROOT/baseline/$file && $(cat "$ROOT/baseline/$file") == "$commit" ]]; then return 0; fi
  done
  rm -rf "$ROOT/baseline"
  mkdir -p "$ROOT/baseline"
  logged tar -C "$ROOT/avial" --exclude=./build -cf "$ROOT/baseline/source.tar" .
  logged tar -C "$ROOT/baseline" -xf "$ROOT/baseline/source.tar"
  rm -f "$ROOT/baseline/source.tar"
  (cd "$ROOT/baseline" && logged git apply --whitespace=nowarn BASELINE.diff) || fail "BASELINE.diff does not apply"
  echo "$commit" > "$ROOT/baseline/commit"
}

step info "the runtime"
. /etc/os-release
echo "OS: $PRETTY_NAME ($VERSION_CODENAME), $(nproc) CPUs, $(free -g | awk '/Mem:/ {print $2}') GB"
command -v nvidia-smi > /dev/null || fail "no nvidia-smi: is this a GPU runtime (Runtime > Change runtime type)?"
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv,noheader |
  sed 's/^/GPU: /' || fail "nvidia-smi sees no GPU"
[[ -x $CUDA/bin/ptxas ]] || fail "no CUDA toolkit at $CUDA (set CUDA_HOME)"
echo "CUDA toolkit: $("$CUDA/bin/ptxas" --version | grep -o 'release [0-9.]*')"
[[ -f $CUDA/nvvm/libdevice/libdevice.10.bc ]] || fail "no $CUDA/nvvm/libdevice/libdevice.10.bc"
libcuda_dir=""
for d in /usr/lib64-nvidia /usr/lib/x86_64-linux-gnu /usr/local/nvidia/lib64; do
  if [[ -e $d/libcuda.so ]]; then libcuda_dir=$d; break; fi
done
[[ -n $libcuda_dir ]] || fail "no libcuda.so (the CUDA driver library)"
echo "libcuda: $libcuda_dir"

if [[ -n $apply ]]; then
  step apply "$(basename "$apply")"
  [[ -d $ROOT/avial ]] || fail "no unpacked bundle in $ROOT/avial"
  unpack_baseline
  (cd "$ROOT/avial" && logged git apply --whitespace=nowarn "$apply") || fail "the diff does not apply"
  name=$(basename "$apply" .diff)
  head=${name##*-}
  sed -i "s/^commit=.*/commit=$head (bundle + $name)/" "$ROOT/avial/BUNDLE_INFO"
  echo "applied; BUNDLE_INFO commit=$head"
  # The rest as the diff left it.
  exec env -u DHIR_SETUP_COPY bash "$ROOT/avial/tools/colab/setup.sh" --rebuild
elif [[ $rebuild == 0 ]]; then
  step apt "LLVM $LLVM_VER from apt.llvm.org ($VERSION_CODENAME), Open MPI, hwloc (a few minutes)"
  if [[ ! -x /usr/lib/llvm-$LLVM_VER/bin/mlir-translate ]]; then
    install -d -m 0755 /etc/apt/keyrings
    logged curl -fsSL -o /etc/apt/keyrings/apt.llvm.org.asc https://apt.llvm.org/llvm-snapshot.gpg.key
    echo "deb [signed-by=/etc/apt/keyrings/apt.llvm.org.asc] http://apt.llvm.org/$VERSION_CODENAME/" \
      "llvm-toolchain-$VERSION_CODENAME-$LLVM_VER main" > /etc/apt/sources.list.d/llvm-$LLVM_VER.list
    logged apt-get update
    logged apt-get install -y -q cmake ninja-build pkg-config openmpi-bin libopenmpi-dev libhwloc-dev hwloc zip \
      llvm-$LLVM_VER-dev llvm-$LLVM_VER-tools libmlir-$LLVM_VER-dev mlir-$LLVM_VER-tools clang-$LLVM_VER \
      libomp-$LLVM_VER-dev
  fi
  LLVM_CONFIG=/usr/lib/llvm-$LLVM_VER/bin/llvm-config
  llvm_version=$("$LLVM_CONFIG" --version)
  echo "LLVM $llvm_version; $(mpirun --version 2>&1 | head -1)"

  step cuda-rt "libmlir_cuda_runtime for LLVM $llvm_version against CUDA at $CUDA"
  if [[ -e /usr/lib/llvm-$LLVM_VER/lib/libmlir_cuda_runtime.so ]]; then
    MGPU=/usr/lib/llvm-$LLVM_VER/lib
    echo "packaged: $MGPU/libmlir_cuda_runtime.so"
  else
    mkdir -p "$MGPU"
    if [[ -n ${DHIR_COLAB_CACHE:-} && -f $DHIR_COLAB_CACHE/mgpu-$llvm_version/libmlir_cuda_runtime.so ]]; then
      cp "$DHIR_COLAB_CACHE/mgpu-$llvm_version/libmlir_cuda_runtime.so" "$MGPU/"
      echo "$llvm_version" > "$MGPU/version"
      echo "restored from $DHIR_COLAB_CACHE/mgpu-$llvm_version"
    fi
    if [[ ! -f $MGPU/libmlir_cuda_runtime.so || ! -f $MGPU/version || $(cat "$MGPU/version") != "$llvm_version" ]]; then
      src=https://raw.githubusercontent.com/llvm/llvm-project/llvmorg-$llvm_version/mlir/lib/ExecutionEngine/CudaRuntimeWrappers.cpp
      logged curl -fsSL -o "$MGPU/CudaRuntimeWrappers.cpp" "$src" || fail "cannot download $src"
      logged "/usr/lib/llvm-$LLVM_VER/bin/clang++" -O2 -fPIC -shared -std=c++17 "$MGPU/CudaRuntimeWrappers.cpp" \
        -I"/usr/lib/llvm-$LLVM_VER/include" -I"$CUDA/include" -L"$libcuda_dir" -lcuda \
        -o "$MGPU/libmlir_cuda_runtime.so"
    fi
    echo "$llvm_version" > "$MGPU/version"
    if [[ -n ${DHIR_COLAB_CACHE:-} ]]; then
      mkdir -p "$DHIR_COLAB_CACHE/mgpu-$llvm_version"
      cp "$MGPU/libmlir_cuda_runtime.so" "$DHIR_COLAB_CACHE/mgpu-$llvm_version/"
    fi
    echo "built: $MGPU/libmlir_cuda_runtime.so ($(nm -D --defined-only "$MGPU/libmlir_cuda_runtime.so" | grep -c ' mgpu') mgpu functions)"
  fi
  echo "$MGPU" > "$ROOT/.mgpu_dir"
  echo "$libcuda_dir" > "$ROOT/.libcuda_dir"
  if [[ $toolchain_only == 1 ]]; then
    echo "toolchain ready; run setup.sh again with the bundle"
    exit 0
  fi

  step unpack "the bundle"
  if [[ -z $bundle ]]; then
    bundle=$(ls -t /content/dhir-bundle-*.tar.gz 2>/dev/null | head -1 || true)
    [[ -n $bundle ]] || fail "no bundle: upload dhir-bundle-<sha>.tar.gz to /content or pass --bundle FILE"
  fi
  # Replace the source tree but keep its build directory: ninja rebuilds what changed. The build directory waits in
  # $ROOT/build.keep while the trees are swapped; an unpack interrupted then (a runtime disconnect) left it there,
  # and it goes back first. An interrupted unpack's unpack.tmp is never reused: it may hold files of another bundle.
  if [[ -d $ROOT/build.keep && ! -d $ROOT/avial/build ]]; then
    mkdir -p "$ROOT/avial"
    mv "$ROOT/build.keep" "$ROOT/avial/build"
  fi
  rm -rf "$ROOT/unpack.tmp" "$ROOT/build.keep"
  mkdir -p "$ROOT/unpack.tmp"
  logged tar -xzf "$bundle" -C "$ROOT/unpack.tmp"
  if [[ -d $ROOT/avial/build ]]; then mv "$ROOT/avial/build" "$ROOT/build.keep"; fi
  rm -rf "$ROOT/avial" "$ROOT/models"
  mv "$ROOT/unpack.tmp/avial" "$ROOT/unpack.tmp/models" "$ROOT/"
  if [[ -d $ROOT/build.keep ]]; then
    rm -rf "$ROOT/avial/build"
    mv -T "$ROOT/build.keep" "$ROOT/avial/build"
  fi
  rm -rf "$ROOT/unpack.tmp"
  unpack_baseline
  echo "$(basename "$bundle"): $(grep -E '^(commit|branch)=' "$ROOT/avial/BUNDLE_INFO" | tr '\n' ' ')"
else
  [[ -f $ROOT/.mgpu_dir && -d $ROOT/avial ]] || fail "--rebuild needs a full setup first"
  MGPU=$(cat "$ROOT/.mgpu_dir"); libcuda_dir=$(cat "$ROOT/.libcuda_dir")
fi
LLVM_CONFIG=/usr/lib/llvm-$LLVM_VER/bin/llvm-config

step build "dhir-opt and its libraries ($(nproc) jobs; about 15 minutes the first time)"
B=$ROOT/avial/build
if [[ ! -d $B && -n ${DHIR_COLAB_CACHE:-} && -f $DHIR_COLAB_CACHE/build.tar ]]; then
  logged tar -xf "$DHIR_COLAB_CACHE/build.tar" -C "$ROOT/avial"
  echo "restored the build directory from $DHIR_COLAB_CACHE/build.tar"
fi
logged cmake -G Ninja -S "$ROOT/avial" -B "$B" -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_DIR=/usr/lib/llvm-$LLVM_VER/lib/cmake/llvm -DMLIR_DIR=/usr/lib/llvm-$LLVM_VER/lib/cmake/mlir
targets=(dhir-opt dhir_runtime dhir_profile dhir_gpu dhir_mock_gpu)
# Two jobs, and one if that runs out of memory.
if ! logged ninja -C "$B" -j "$(nproc)" "${targets[@]}"; then
  echo "retrying with one job"
  logged ninja -C "$B" -j 1 "${targets[@]}"
fi
"$B/bin/dhir-opt" --version | head -3 >> "$LOGS/build.log"
if [[ -n ${DHIR_COLAB_CACHE:-} ]]; then
  mkdir -p "$DHIR_COLAB_CACHE"
  logged tar -cf "$DHIR_COLAB_CACHE/build.tar.tmp" -C "$ROOT/avial" build
  mv "$DHIR_COLAB_CACHE/build.tar.tmp" "$DHIR_COLAB_CACHE/build.tar"
  echo "saved the build directory to $DHIR_COLAB_CACHE/build.tar"
fi
echo "built $(ls "$B/bin/dhir-opt") and $(cd "$B" && ls libdhir_*.a | tr '\n' ' ')"

# A bundle made with --baseline: the build of an older commit too, for check (g). An unpacked bundle (Kaggle) comes
# without the unpack step.
step baseline "dhir-opt and its libraries of the older commit, if the bundle has one (as long again)"
unpack_baseline
if [[ -f $ROOT/avial/BASELINE.diff ]]; then
  baseline=$(sed -n 's/^baseline=//p' "$ROOT/avial/BUNDLE_INFO")
  if [[ ! -f $ROOT/baseline/built ]]; then
    logged cmake -G Ninja -S "$ROOT/baseline" -B "$ROOT/baseline/build" -DCMAKE_BUILD_TYPE=Release \
      -DLLVM_DIR=/usr/lib/llvm-$LLVM_VER/lib/cmake/llvm -DMLIR_DIR=/usr/lib/llvm-$LLVM_VER/lib/cmake/mlir
    if ! logged ninja -C "$ROOT/baseline/build" -j "$(nproc)" "${targets[@]}"; then
      echo "retrying with one job"
      logged ninja -C "$ROOT/baseline/build" -j 1 "${targets[@]}"
    fi
    echo "$baseline" > "$ROOT/baseline/built"
  fi
  echo "built $ROOT/baseline at ${baseline:0:10}"
else
  echo "none"
fi

step env "$ROOT/colab_env.sh"
# The GPU's architecture (compute capability 7.5 is sm_75): the checked-in GPU configs are for the cluster's
# sm_61 GPUs, and the checks and lit retarget them to this one.
cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>> "$LOGS/env.log" | head -1 | tr -d ' .' || true)
[[ $cc =~ ^[0-9]+$ ]] || fail "nvidia-smi does not report the GPU's compute capability (got '$cc')"
GPU_ARCH=sm_$cc
echo "GPU architecture: $GPU_ARCH"
cat > "$ROOT/colab_env.sh" <<ENV
# Written by tools/colab/setup.sh; sourced by run_gpu_checks.sh.
export DHIR_COLAB=$ROOT
export PATH=/usr/lib/llvm-$LLVM_VER/bin:$CUDA/bin:\$PATH
export LD_LIBRARY_PATH=/usr/lib/llvm-$LLVM_VER/lib:$MGPU:$libcuda_dir\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}
export LLVM_CONFIG=$LLVM_CONFIG
# The CUDA toolkit: libdevice for math in kernels, ptxas for --gpu-binary-format=bin/fatbin.
export CUDA_HOME=$CUDA
# The architecture to compile for: run_gpu_checks.sh and lit retarget the GPU configs to it.
export DHIR_GPU_ARCH=$GPU_ARCH
export DHIR_GPU_LDFLAGS="-L$MGPU -Wl,-rpath,$MGPU -lmlir_cuda_runtime -L$libcuda_dir -Wl,-rpath,$libcuda_dir -lcuda"
# Colab runs as root, in a container; Open MPI 4's shared-memory single copy (CMA) needs ptrace rights there.
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
export OMPI_MCA_btl_vader_single_copy_mechanism=none
export DHIR_MPI_IMPL=openmpi
export DHIR_MPIRUN_FLAGS="--oversubscribe"
ENV
cat "$ROOT/colab_env.sh" >> "$LOGS/env.log"
# shellcheck disable=SC1091
. "$ROOT/colab_env.sh"

step smoke "hwloc sees the GPU; a GPU kernel compiles to PTX with libdevice"
# What the runtime counts as the node's GPUs: NVIDIA (10de) PCI devices of class 03 (display).
lstopo-no-graphics -v --whole-io >> "$LOGS/smoke.log" 2>&1 || true
gpus=$(grep -cE 'id=10de:[0-9a-f]+ class=03' "$LOGS/smoke.log" || true)
echo "hwloc: $gpus NVIDIA display device(s)"
[[ $gpus -ge 1 ]] || fail "hwloc finds no NVIDIA display device, so no rank would match a GPU node"
sed "s/\"sm_[0-9]*\"/\"$DHIR_GPU_ARCH\"/" "$ROOT/avial/tests/configs/system_config_1_gpu.json" \
  > "$LOGS/smoke_config.json"
logged "$B/bin/dhir-opt" "$ROOT/avial/tests/linalg/compile/gpu_math_libdevice.mlir" \
  "$LOGS/smoke_config.json" --mpi-impl="$DHIR_MPI_IMPL" --linalg-to-dhir --std-to-dhir \
  --dhir-to-mpi --lower-to-llvm -o "$LOGS/smoke_kernel.mlir"
python3 "$ROOT/avial/tests/linalg/compile/Inputs/extract_ptx.py" "$LOGS/smoke_kernel.mlir" act_kernel \
  > "$LOGS/smoke_kernel.ptx"
if grep -q '__nv_' "$LOGS/smoke_kernel.ptx"; then fail "libdevice was not linked into the PTX"; fi
logged ptxas -arch="$DHIR_GPU_ARCH" "$LOGS/smoke_kernel.ptx" -o /dev/null
echo "PTX for $DHIR_GPU_ARCH with libdevice linked; ptxas accepts it"
echo "SETUP OK: now run  bash $ROOT/avial/tools/colab/run_gpu_checks.sh"
rm -f "$DHIR_SETUP_COPY"
