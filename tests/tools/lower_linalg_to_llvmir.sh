#!/usr/bin/env bash
# usage: lower_linalg_to_llvmir.sh in.mlir out.ll
# linalg (tensors or memrefs) -> mlir-opt bufferize -> dhir-opt -> strip MPI_Init/Finalize -> LLVM IR.
# No MPI needed to run this.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
in=$(realpath "$1"); out=$(realpath -m "$2")
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT

"$MLIR_OPT" "$in" $DHIR_BUFFERIZE_FLAGS > "$work/bufferized.mlir"
"$DHIR_OPT" "$work/bufferized.mlir" "$DHIR_CONFIG" $DHIR_PIPELINE > "$work/lowered.mlir"

grep -Ev "$DHIR_STRIP_MPI_REGEX" "$work/lowered.mlir" > "$work/stripped.mlir" || true
removed=$(( $(wc -l < "$work/lowered.mlir") - $(wc -l < "$work/stripped.mlir") ))
echo "[lower] removed $removed MPI init/finalize line(s) from kernel" >&2

"$MLIR_TRANSLATE" --mlir-to-llvmir "$work/stripped.mlir" -o "$out"
