#!/usr/bin/env bash
# Usage: tests/parboil/run_dhir.sh <kernel|all> [ranks] [--keep] [--verbose] [--workdir DIR]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUITE=parboil
ALL_KERNELS=(
    sgemm
    spmv
    stencil
    histo
    cutcp
    mri_q
    mri_gridding
    sad
    tpacf
    bfs
    lbm
)
source "$SCRIPT_DIR/../bench/run_suite.sh"
