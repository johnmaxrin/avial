#!/usr/bin/env bash
# Runs the GPU checks (a)-(f) on Colab, after setup.sh; see gpu_checks.py for what each check does, and COLAB.md.
#
#   bash run_gpu_checks.sh [--only REGEX] [--iters N] [--mock] [--gpu-arch sm_NN]
#
# Writes $DHIR_COLAB/gpu_report.txt (paste it back) and $DHIR_COLAB/gpu_logs.zip (all logs), and prints the report.
# Exits non-zero if any check fails.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=${DHIR_COLAB:-$(cd "$here/../../.." && pwd)}
if [[ -f $root/colab_env.sh ]]; then
  # shellcheck disable=SC1091
  . "$root/colab_env.sh"
elif [[ " $* " != *" --mock "* ]]; then
  echo "run_gpu_checks.sh: no $root/colab_env.sh: run setup.sh first" >&2
  exit 2
fi
# Open MPI refuses to run as root without these (Colab runs everything as root).
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
exec python3 "$here/gpu_checks.py" --root "$root" "$@"
