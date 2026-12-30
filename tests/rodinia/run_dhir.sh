#!/usr/bin/env bash
# Usage: tests/rodinia/run_dhir.sh <kernel|all> [ranks] [--keep] [--verbose] [--workdir DIR]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUITE=rodinia
ALL_KERNELS=(
    hotspot
    hotspot3D
    srad
    pathfinder
    lud
    gaussian
    dwt2d
    nw
    bfs
    b_plus_tree
    cfd
    lavaMD
    myocyte
    particlefilter
    kmeans
    backprop
    nn
    heartwall
    leukocyte
    streamcluster
    hybridsort
    huffman
    mummergpu
)
source "$SCRIPT_DIR/../bench/run_suite.sh"
