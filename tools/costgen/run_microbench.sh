#!/bin/bash
# Run the microbenchmarks on a performance core and on an efficiency core
# (`taskpolicy -b` keeps a process on the efficiency cores on Apple Silicon),
# and print how many times slower the efficiency core is for each test.
#
# Usage: ./run_microbench.sh
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
clang -O2 -o "$HERE/microbench" "$HERE/microbench.c"
B="$HERE/microbench"

# Array sizes chosen around the M4's caches: efficiency-cluster L2 is 4 MB,
# performance-cluster L2 is 16 MB; 256 MB per array is far beyond both (main memory).
TESTS=("triad 0.25" "triad 1" "triad 4" "triad 16" "triad 256" "fma")

value() { awk '{for (i=1;i<=NF;i++) if ($i ~ /GB\/s|GFLOP\/s/) print $(i-1)}'; }

printf "%-14s %12s %12s %10s\n" "test" "fast core" "slow core" "slowdown"
for t in "${TESTS[@]}"; do
  fast=$($B $t | value)
  slow=$(taskpolicy -b $B $t | value)
  unit=$([ "${t%% *}" = fma ] && echo GFLOP/s || echo GB/s)
  label=$([ "${t%% *}" = fma ] && echo "fma" || echo "triad ${t#* }MB")
  printf "%-14s %8s %-7s %4s %-7s %6.2fx\n" "$label" "$fast" "$unit" "$slow" "$unit" \
    "$(echo "$fast / $slow" | bc -l)"
done
