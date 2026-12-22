#!/usr/bin/env bash
# Usage: record_llvm.sh VERSION
# Prints, as Markdown, which build of LLVM VERSION's (e.g. 23) Debian packages is installed. The CI jobs add it to
# their summary page: apt.llvm.org keeps only its latest build, so two runs of one commit may test different compilers.
set -euo pipefail
version=$1
echo "### LLVM $version packages"
echo '```'
if config=$(command -v "llvm-config-$version"); then
  echo "llvm-config --version: $("$config" --version)"
fi
# The version of apt.llvm.org's packages has the epoch 1 and names the commit: 1:23.1.8~++20261201...+<commit>-...
dpkg-query -W -f '${db:Status-Status} ${Package} ${Version}\n' |
  awk -v v="$version" '$1 == "installed" && $3 ~ "^(1:)?" v "\\." && $2 ~ /llvm|mlir|clang|omp/ { print $2, $3; n++ }
                       END { if (!n) print "no packages of LLVM " v " found" }'
echo '```'
