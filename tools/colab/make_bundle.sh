#!/usr/bin/env bash
# Makes the bundle the Colab kit runs from (see COLAB.md). Runs here, not on Colab.
#
#   tools/colab/make_bundle.sh [-o DIR] [--no-export]
#       DIR/dhir-bundle-<sha>.tar.gz: the source tree at HEAD (git archive; uncommitted changes are left out, and
#       the script says so), plus the exported models (MLIR, inputs, PyTorch goldens) from $DHIR_MODEL_CACHE
#       (default ~/.cache/dhir-models), so Colab needs neither access to this branch nor torch-mlir. The models are
#       exported first if they are missing or stale (frontends/torch/export.py, a no-op when current; it needs the
#       Python with torch-mlir: $DHIR_PYTHON, default .venv-linalg-tests/bin/python). --no-export takes the cache
#       as it is.
#   tools/colab/make_bundle.sh --diff-since SHA [-o DIR]
#       DIR/dhir-update-<sha>-<head>.diff: the source changes from SHA to HEAD (git diff --binary), small enough to
#       paste into a Colab cell; setup.sh --apply FILE applies it to an unpacked bundle of SHA.
#
# Layout of the bundle: avial/ (the source, with avial/BUNDLE_INFO: commit, branch, date) and models/<model>/.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo"
out=$repo/build/colab; export_models=1; since=""
MODELS=(mlp resnet18 transformer_block)
while [[ $# -gt 0 ]]; do
  case $1 in
    -o) out=$2; shift 2;;
    --no-export) export_models=0; shift;;
    --diff-since) since=$2; shift 2;;
    -h|--help) sed -n '2,18p' "$0"; exit 0;;
    *) echo "make_bundle.sh: unknown argument $1" >&2; exit 2;;
  esac
done
mkdir -p "$out"
head=$(git rev-parse --short=10 HEAD)
if [[ -n $(git status --porcelain --untracked-files=no) ]]; then
  echo "make_bundle.sh: note: uncommitted changes are not in the bundle (it is made from HEAD $head):" >&2
  git status --short --untracked-files=no | sed 's/^/  /' >&2
fi

if [[ -n $since ]]; then
  base=$(git rev-parse --short=10 "$since")
  diff=$out/dhir-update-$base-$head.diff
  git diff --binary "$base" HEAD > "$diff"
  echo "$diff ($(wc -c < "$diff") bytes, $(git rev-list --count "$base..HEAD") commits)"
  exit 0
fi

cache=${DHIR_MODEL_CACHE:-$HOME/.cache/dhir-models}
python=${DHIR_PYTHON:-$repo/.venv-linalg-tests/bin/python}
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/models"
for m in "${MODELS[@]}"; do
  if [[ $export_models == 1 ]]; then
    "$python" frontends/torch/export.py --model "$m" --out "$cache/$m" ||
      { echo "make_bundle.sh: exporting $m failed (DHIR_PYTHON=$python; or pass --no-export)" >&2; exit 1; }
  fi
  for f in "$m.mlir" "$m.json" "$m.in0.bin" "$m.expected0.bin"; do
    [[ -f $cache/$m/$f ]] || { echo "make_bundle.sh: no $cache/$m/$f: export the model first" >&2; exit 1; }
  done
  # Only the current export's files (an older layout may have left others).
  mkdir -p "$stage/models/$m"
  cp "$cache/$m/$m".{mlir,json} "$cache/$m/$m".in[0-9]*.bin "$cache/$m/$m".expected[0-9]*.bin "$stage/models/$m/"
done

git archive --format=tar --prefix=avial/ HEAD | tar -x -C "$stage"
{
  echo "commit=$(git rev-parse HEAD)"
  echo "branch=$(git rev-parse --abbrev-ref HEAD)"
  echo "subject=$(git log -1 --format=%s)"
  echo "made=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "models=${MODELS[*]}"
} > "$stage/avial/BUNDLE_INFO"
bundle=$out/dhir-bundle-$head.tar.gz
tar -C "$stage" -czf "$bundle" avial models
echo "$bundle ($(du -h "$bundle" | cut -f1))"
