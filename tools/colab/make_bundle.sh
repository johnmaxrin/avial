#!/usr/bin/env bash
# Makes the bundle the Colab kit runs from (see COLAB.md). Runs here, not on Colab.
#
#   tools/colab/make_bundle.sh [-o DIR] [--no-export] [--baseline SHA]
#       DIR/dhir-bundle-<sha>.tar.gz: the source tree at HEAD (git archive; uncommitted changes are left out, and
#       the script says so), plus the exported models (MLIR, inputs, PyTorch goldens) from $DHIR_MODEL_CACHE
#       (default ~/.cache/dhir-models), so Colab needs neither access to this branch nor torch-mlir. The models are
#       exported first if they are missing or stale (frontends/torch/export.py, a no-op when current; it needs the
#       Python with torch-mlir: $DHIR_PYTHON, default python3). --no-export takes the cache
#       as it is. With --baseline, Colab also builds the compiler and runtimes of commit SHA, and check (g) times
#       their programs next to HEAD's.
#   tools/colab/make_bundle.sh --diff-since SHA [-o DIR]
#       DIR/dhir-update-<sha>-<head>.diff: the source changes from SHA to HEAD (git diff --binary), small enough to
#       paste into a Colab cell; setup.sh --apply FILE applies it to an unpacked bundle of SHA.
#
# Layout of the bundle: avial/ (the source, with avial/BUNDLE_INFO: commit, branch, date) and models/<model>/.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
out=$repo/build/colab; export_models=1; since=""; baseline=""
MODELS=(mlp resnet18 transformer_block resnet18_224_b32)
# Before the cd below: a relative -o DIR is the caller's.
while [[ $# -gt 0 ]]; do
  case $1 in
    -o) case $2 in /*) out=$2 ;; *) out=$PWD/$2 ;; esac; shift 2;;
    --no-export) export_models=0; shift;;
    --diff-since) since=$2; shift 2;;
    --baseline) baseline=$2; shift 2;;
    -h|--help) sed -n '2,16p' "$0"; exit 0;;
    *) echo "make_bundle.sh: unknown argument $1" >&2; exit 2;;
  esac
done
cd "$repo"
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
python=${DHIR_PYTHON:-python3}
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/models"
for m in "${MODELS[@]}"; do
  if [[ $export_models == 1 ]]; then
    "$python" frontends/torch/export.py --model "$m" --out "$cache/$m" ||
      { echo "make_bundle.sh: exporting $m failed (DHIR_PYTHON=$python; or pass --no-export)" >&2; exit 1; }
  fi
  [[ -f $cache/$m/$m.json ]] || { echo "make_bundle.sh: no $cache/$m/$m.json: export the model first" >&2; exit 1; }
  # Only the current export's files, as NAME.json counts them: an older export may have left more inputs or outputs.
  counts=$(python3 -c 'import json, sys; m = json.load(open(sys.argv[1])); print(len(m["inputs"]), len(m["outputs"]))' \
    "$cache/$m/$m.json") || { echo "make_bundle.sh: $cache/$m/$m.json is not an export's description" >&2; exit 1; }
  read -r n_in n_out <<< "$counts"
  files=("$m.mlir" "$m.json")
  for ((i = 0; i < n_in; i++)); do files+=("$m.in$i.bin"); done
  for ((j = 0; j < n_out; j++)); do files+=("$m.expected$j.bin"); done
  mkdir -p "$stage/models/$m"
  for f in "${files[@]}"; do
    [[ -f $cache/$m/$f ]] || { echo "make_bundle.sh: no $cache/$m/$f: export the model first" >&2; exit 1; }
    cp "$cache/$m/$f" "$stage/models/$m/"
  done
done

git archive --format=tar --prefix=avial/ HEAD | tar -x -C "$stage"
{
  echo "commit=$(git rev-parse HEAD)"
  echo "branch=$(git rev-parse --abbrev-ref HEAD)"
  echo "subject=$(git log -1 --format=%s)"
  echo "made=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "models=${MODELS[*]}"
} > "$stage/avial/BUNDLE_INFO"
if [[ -n $baseline ]]; then
  # Turns the source into the baseline's.
  git diff --binary HEAD "$baseline" > "$stage/avial/BASELINE.diff"
  echo "baseline=$(git rev-parse "$baseline")" >> "$stage/avial/BUNDLE_INFO"
fi
bundle=$out/dhir-bundle-$head.tar.gz
tar -C "$stage" -czf "$bundle" avial models
echo "$bundle ($(du -h "$bundle" | cut -f1))"
