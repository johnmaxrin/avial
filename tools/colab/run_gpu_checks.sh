#!/usr/bin/env bash
# Runs the GPU checks (a)-(g) on Colab, after setup.sh; see gpu_checks.py for what each check does, and COLAB.md.
#
#   bash run_gpu_checks.sh [--only REGEX] [--iters N] [--rounds N] [--mock] [--gpu-arch sm_NN]
#
# DIR, where the kit's files go: $DHIR_COLAB if set, else the directory setup.sh set up around this checkout (the
# one that holds colab_env.sh, e.g. /content/dhir). Outside Colab, --mock (testing the kit) uses
# <checkout>/build/colab-checks; anything else needs setup.sh first. The checkout is the one this script is in.
#
# Writes DIR/gpu_report.txt (paste it back) and DIR/gpu_logs.zip (all logs), and prints the report.
# Exits non-zero if any check fails.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
mock=0
[[ " $* " == *" --mock "* ]] && mock=1
if [[ -n ${DHIR_COLAB:-} ]]; then
  root=$DHIR_COLAB
elif [[ -f $repo/../colab_env.sh ]]; then
  root=$(cd "$repo/.." && pwd)
elif [[ $mock == 1 ]]; then
  root=$repo/build/colab-checks
  mkdir -p "$root"
else
  echo "run_gpu_checks.sh: no colab_env.sh next to $repo: run setup.sh first (or pass --mock to test the kit)" >&2
  exit 2
fi
if [[ -f $root/colab_env.sh ]]; then
  # shellcheck disable=SC1091
  . "$root/colab_env.sh"
elif [[ $mock == 0 ]]; then
  echo "run_gpu_checks.sh: no $root/colab_env.sh: run setup.sh first" >&2
  exit 2
fi
# Open MPI refuses to run as root without these (Colab runs everything as root).
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
exec python3 "$here/gpu_checks.py" --root "$root" --repo "$repo" "$@"
