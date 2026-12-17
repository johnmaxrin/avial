#!/usr/bin/env bash
# Usage: fetch_cuda_toolkit.sh VERSION DEST
# Puts the parts of CUDA toolkit VERSION (9.0, 12.9 or 13.0) that compiling GPU kernels needs into DEST, laid out
# like a toolkit: bin/ptxas, bin/fatbinary, nvvm/libdevice/libdevice.10.bc. For DHIR_CUDA_PATH / CUDA_HOME on a
# machine without CUDA (CI); no GPU or driver is needed, and nothing is installed.
#
# The files come from NVIDIA's Ubuntu package repositories, pinned by SHA-256, unpacked with ar and tar:
#   9.0   cuda-core-9-0 (Ubuntu 16.04 repo), the toolkit installed on the cluster: sm_30 to sm_70
#   12.9  cuda-nvcc-12-9 + cuda-nvvm-12-9 (Ubuntu 24.04 repo): sm_50 to sm_121
#   13.0  cuda-nvcc-13-0 + libnvvm-13-0 (Ubuntu 24.04 repo), the toolkit Colab has: sm_75 and newer
set -euo pipefail
[[ $# -eq 2 ]] || { echo "usage: $0 VERSION DEST" >&2; exit 2; }
version=$1 dest=$2
repo=https://developer.download.nvidia.com/compute/cuda/repos
case $version in
  9.0) debs=("ubuntu1604/x86_64/cuda-core-9-0_9.0.176-1_amd64.deb b0965df4a6446689c9865477be8b936778fabcc2f4d0bca4591d68f067af0e9a");;
  12.9) debs=("ubuntu2404/x86_64/cuda-nvcc-12-9_12.9.86-1_amd64.deb 66c11ad4fba8c12c44a1fec346c5125011e2ed519b98a787966dda0df9043b45"
              "ubuntu2404/x86_64/cuda-nvvm-12-9_12.9.86-1_amd64.deb 679b7fa53d30dcb7d2f5f55107274fa502ff18071c6c1235cb941fcbe22a1403");;
  13.0) debs=("ubuntu2404/x86_64/cuda-nvcc-13-0_13.0.88-1_amd64.deb 394e9c9101dfe18c96e50452bcbb31841bbdca5c946fc7698105228ba9af1d08"
              "ubuntu2404/x86_64/libnvvm-13-0_13.0.88-1_amd64.deb 2539ff7ba030f4fbe1093644bff608d1b91256ca34076fc5be7aa579c3b657ff");;
  *) echo "$0: no pinned packages for CUDA $version (9.0, 12.9 or 13.0)" >&2; exit 2;;
esac

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/root"
for entry in "${debs[@]}"; do
  read -r path sha <<< "$entry"
  deb=$work/$(basename "$path")
  curl -fsSL --retry 3 -o "$deb" "$repo/$path"
  echo "$sha  $deb" | sha256sum -c --quiet - || { echo "$0: $(basename "$path"): SHA-256 mismatch" >&2; exit 1; }
  # A .deb is an ar archive; the files are in data.tar.*.
  (cd "$work" && ar x "$deb" && tar -xf data.tar.* -C root && rm -f data.tar.* control.tar.* debian-binary)
done
src=$work/root/usr/local/cuda-$version
for f in bin/ptxas bin/fatbinary nvvm/libdevice/libdevice.10.bc; do
  [[ -e $src/$f ]] || { echo "$0: CUDA $version: the packages have no $f" >&2; exit 1; }
done
mkdir -p "$dest"
cp -a "$src/." "$dest/"
echo "CUDA $version: $dest/bin/ptxas, $dest/bin/fatbinary, $dest/nvvm/libdevice/libdevice.10.bc"
