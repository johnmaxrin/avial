#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec python3 "$here/../bench/check_lowering.py" --suite "$(basename "$here")" \
    --ranks 4 --output "$here/test_output" "$@"
