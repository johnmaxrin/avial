#!/usr/bin/env bash
# Usage: add_apt_llvm_org.sh VERSION
# Adds apt.llvm.org's packages of LLVM VERSION (e.g. 23) for this Ubuntu or Debian release and updates the package lists.
# It installs nothing.
set -euo pipefail
version=$1
. /etc/os-release
sudo install -d -m 0755 /etc/apt/keyrings
curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key | sudo tee /etc/apt/keyrings/apt.llvm.org.asc > /dev/null
echo "deb [signed-by=/etc/apt/keyrings/apt.llvm.org.asc] http://apt.llvm.org/${VERSION_CODENAME}/ llvm-toolchain-${VERSION_CODENAME}-${version} main" \
  | sudo tee "/etc/apt/sources.list.d/llvm-${version}.list"
sudo apt-get update
