#!/usr/bin/env bash
# Usage: build_and_run_mpi.sh kernel.mlir --driver driver.c [--np N] [--config path.json] [--expect-fail]
#                             [--profile] [--build-only PROG] [--gpu | --mock-gpu] [--gpu-ranks N]
#                             [-- driver-args...]
# --profile (or DHIR_PROFILE=1): link the PMPI profiler libdhir_profile (libs/dhirProfile.h) ahead of the MPI
# libraries, so the driver's dh_bench_end / dhir_prof_report print per-rank MPI counts and times.
# --build-only PROG: build the program for --np/--config, copy it to PROG, and do not run it.
# --gpu: the config has GPU nodes; link MLIR's CUDA runtime wrappers ($DHIR_GPU_LDFLAGS, see env.sh).
# --mock-gpu: the same, but link the mock GPU runtime (tests/tools/mock_gpu) instead, and set DHIR_FAKE_GPU_COUNT
# (default 1) so that ranks match GPU nodes on a host without GPUs. Kernels do not run, so drivers skip their result
# check; after the run, each rank's log of GPU calls is printed, prefixed with "mock-gpu rank R: ".
# --gpu-ranks N: only ranks 0..N-1 see GPUs; the others run with CUDA_VISIBLE_DEVICES= (empty), so they match CPU
# nodes, as `mpirun -np N -x CUDA_VISIBLE_DEVICES=0 prog : -np M -x CUDA_VISIBLE_DEVICES= prog` would arrange.
# --expect-fail: the program must build, then fail when run (e.g. a run-time check aborts). The script succeeds
# only if it does; output is passed through for FileCheck.
#
# DHIR_CONFIG_KIND (cpu, hetero or gpu; default cpu): the cluster of a run that names no --config, for its N ranks:
#   cpu     configs/system_config_<N>_cpu.json
#   hetero  the same with one GPU on node0: rank 0 sees a GPU (as --gpu-ranks 1), the other ranks do not
#   gpu     the same with one GPU on every node
# The GPUs' architecture is DHIR_GPU_ARCH (default: that of configs/system_config_1_gpu.json, the cluster's sm_61).
# The GPU kinds link the GPU runtime DHIR_GPU_RUNTIME names: mock (the default, as --mock-gpu) or cuda (as --gpu).
# Under the mock, a run also fails if a rank leaves device memory allocated. With DHIR_MOCK_GPU_ASAN=1, the program is
# built with AddressSanitizer, and stops if the host uses a buffer whose newer contents are on the device.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/env.sh"

mlir=$(realpath "$1"); shift
driver=""; np=4; cfg=""; expect_fail=0; profile=${DHIR_PROFILE:-0}; build_only=""; gpu=""; gpu_ranks=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --driver) driver=$(realpath "$2"); shift 2;;
    --np) np=$2; shift 2;;
    --config) cfg=$(realpath "$2"); shift 2;;
    --expect-fail) expect_fail=1; shift;;
    --profile) profile=1; shift;;
    --build-only) build_only=$(realpath -m "$2"); shift 2;;
    --gpu) gpu=cuda; shift;;
    --mock-gpu) gpu=mock; shift;;
    --gpu-ranks) gpu_ranks=$2; shift 2;;
    --) shift; break;;
    *) die "unknown arg $1";;
  esac
done
[[ -n $driver ]] || die "--driver required"
[[ -z $gpu_ranks || $gpu_ranks =~ ^[0-9]+$ ]] || die "--gpu-ranks takes a number of ranks, not $gpu_ranks"
export DHIR_CONFIG="${cfg:-$TESTS_DIR/configs/system_config_${np}_cpu.json}"
[[ -f $DHIR_CONFIG ]] || die "no $DHIR_CONFIG for np=$np"
kind=${DHIR_CONFIG_KIND:-cpu}
case $kind in cpu|hetero|gpu) ;; *) die "bad DHIR_CONFIG_KIND=$kind: expected cpu, hetero or gpu";; esac

dh_init_work mpi "$(basename "$mlir" .mlir)"
if [[ -z $cfg && $kind != cpu && -z $gpu ]]; then
  case ${DHIR_GPU_RUNTIME:-mock} in
    mock) gpu=mock;;
    cuda) gpu=cuda;;
    *) die "bad DHIR_GPU_RUNTIME=$DHIR_GPU_RUNTIME: expected mock or cuda";;
  esac
  [[ $kind == hetero ]] && gpu_ranks=${gpu_ranks:-1}
  python3 - "$DHIR_CONFIG" "$kind" "${DHIR_GPU_ARCH:-}" "$TESTS_DIR/configs/system_config_1_gpu.json" \
    > "$DHIR_WORK/config.json" <<'PY'
import json, sys
base, kind, arch, gpu_config = sys.argv[1:]
if not arch:
    arch = next(g["arch"] for n in json.load(open(gpu_config))["nodes"].values() for g in n["gpus"])
cfg = json.load(open(base))
for i, node in enumerate(cfg["cluster"]["node_ids"]):
    if kind == "gpu" or i == 0:
        cfg["nodes"][node]["gpus"] = [{"id": 0, "arch": arch}]
json.dump(cfg, sys.stdout, indent=2)
PY
  export DHIR_CONFIG="$DHIR_WORK/config.json"
fi
read -ra ld_flags <<< "$DHIR_LDFLAGS"
if [[ $profile == 1 ]]; then
  [[ -f $BUILD_DIR/libdhir_profile.a ]] || die "no $BUILD_DIR/libdhir_profile.a: build target dhir_profile"
  # Whole archive: the driver refers to the profiler only weakly, which would not pull it out of the archive.
  # The MPI compiler wrapper adds the MPI libraries after these flags, so the wrappers take precedence.
  ld_flags=(-Wl,--whole-archive "$BUILD_DIR/libdhir_profile.a" -Wl,--no-whole-archive "${ld_flags[@]}")
fi
if [[ -n $gpu ]]; then
  [[ -f $BUILD_DIR/libdhir_gpu.a ]] || die "no $BUILD_DIR/libdhir_gpu.a: build target dhir_gpu"
  read -ra wrap_flags <<< "$DHIR_GPU_WRAP_FLAGS"
  ld_flags+=("${wrap_flags[@]}")
fi
if [[ $gpu == cuda ]]; then
  read -ra gpu_flags <<< "$DHIR_GPU_LDFLAGS"
  ld_flags+=("${gpu_flags[@]}")
elif [[ $gpu == mock ]]; then
  [[ -f $BUILD_DIR/libdhir_mock_gpu.a ]] || die "no $BUILD_DIR/libdhir_mock_gpu.a: build target dhir_mock_gpu"
  ld_flags+=("$BUILD_DIR/libdhir_mock_gpu.a")
  export DHIR_FAKE_GPU_COUNT=${DHIR_FAKE_GPU_COUNT:-1}
  export DHIR_MOCK_GPU_LOG="$DHIR_WORK/mock_gpu.log"
  [[ ${DHIR_MOCK_GPU_ASAN:-0} == 1 ]] && ld_flags=(-fsanitize=address "${ld_flags[@]}")
fi
read -ra mpirun_flags <<< "$DHIR_MPIRUN_FLAGS"
# What each rank runs: the program, or a wrapper that hides the GPUs from ranks >= --gpu-ranks.
launch=("$DHIR_WORK/prog")
if [[ -n $gpu_ranks ]]; then
  launch=("$(command -v bash)" -c \
    'r=${OMPI_COMM_WORLD_RANK:-${PMI_RANK:-0}}; if (( r >= $0 )); then export CUDA_VISIBLE_DEVICES=; fi; exec "$@"' \
    "$gpu_ranks" "$DHIR_WORK/prog")
fi

bash "$here/lower_linalg_to_llvmir.sh" "$mlir" "$DHIR_WORK/kernel.ll"
if [[ $gpu == mock && ${DHIR_MOCK_GPU_ASAN:-0} == 1 ]]; then
  # AddressSanitizer checks only functions with this attribute, which clang sets on those it compiles from C.
  sed -i -E 's/^(define .*\))([^)]*) \{$/\1 sanitize_address\2 {/' "$DHIR_WORK/kernel.ll"
fi
"$MPICC" -g -I"$here" -c "$driver" -o "$DHIR_WORK/driver.o"
read -ra kernel_opt <<< "$DHIR_KERNEL_OPT"
"$MPICXX" -g "${kernel_opt[@]}" "$DHIR_WORK/driver.o" "$DHIR_WORK/kernel.ll" "${ld_flags[@]}" -o "$DHIR_WORK/prog"
if [[ -n $build_only ]]; then
  cp "$DHIR_WORK/prog" "$build_only"
  exit 0
fi

if [[ $gpu == mock && ${DHIR_MOCK_GPU_ASAN:-0} == 1 ]]; then
  # For the program alone: a dhir-opt built with AddressSanitizer needs allow_user_poisoning=0 (see
  # .github/workflows/sanitizer-tests.yml). MPI libraries leave memory allocated, and Open MPI's patches of libc crash
  # AddressSanitizer.
  export ASAN_OPTIONS="${ASAN_OPTIONS:+$ASAN_OPTIONS:}detect_leaks=0:allow_user_poisoning=1"
  export OMPI_MCA_memory=^patcher
fi

# The mock GPU runtime's per-rank logs, in rank order.
print_mock_logs() {
  [[ $gpu == mock ]] || return 0
  local r
  for ((r = 0; r < np; r++)); do
    [[ -f $DHIR_MOCK_GPU_LOG.$r ]] && sed "s/^/mock-gpu rank $r: /" "$DHIR_MOCK_GPU_LOG.$r"
  done
  return 0
}

cd "$DHIR_WORK"
if [[ $expect_fail == 1 ]]; then
  # When a rank aborts, the launcher may tear the job down before it forwards what the ranks wrote: MPICH 4.3's
  # Hydra drops all of it in about half the runs. So each rank appends its stderr to a file itself, and the
  # file is printed once mpirun returns.
  errlog="$DHIR_WORK/ranks.stderr"
  : > "$errlog"
  status=0
  "$MPIRUN" "${mpirun_flags[@]}" -np "$np" "$(command -v bash)" -c 'exec "$@" 2>> "$0"' "$errlog" \
    "${launch[@]}" "$@" || status=$?
  cat "$errlog" >&2
  print_mock_logs
  [[ $status -ne 0 ]] || die "expected the program to fail, but it succeeded"
  exit 0
fi
"$MPIRUN" "${mpirun_flags[@]}" -np "$np" "${launch[@]}" "$@"
print_mock_logs
# grep reads the logs itself: under pipefail, `cat | grep -q` can fail with SIGPIPE when grep stops at the first
# match of a large log, and the leak would go unreported.
if [[ $gpu == mock ]] && grep -qs '^leak ' "$DHIR_MOCK_GPU_LOG".*; then
  die "a rank left device memory allocated (the mock-gpu leak lines above)"
fi
