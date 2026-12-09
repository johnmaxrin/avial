#!/usr/bin/env bash
# Usage: lower_linalg_to_llvmir.sh in.mlir out.ll (linalg -> bufferize -> dhir-opt -> LLVM IR).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
in=$(realpath "$1"); out=$(realpath -m "$2")
dh_init_work lower "$(basename "$in" .mlir)"

read -ra buf_flags <<< "$DHIR_BUFFERIZE_FLAGS"
read -ra pipe_flags <<< "$DHIR_PIPELINE"

"$MLIR_OPT" "$in" "${buf_flags[@]}" > "$DHIR_WORK/bufferized.mlir"
"$DHIR_OPT" "$DHIR_WORK/bufferized.mlir" "$DHIR_CONFIG" "${pipe_flags[@]}" > "$DHIR_WORK/lowered.mlir"
"$MLIR_TRANSLATE" --mlir-to-llvmir "$DHIR_WORK/lowered.mlir" -o "$out"
