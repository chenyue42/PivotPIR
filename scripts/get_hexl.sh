#!/usr/bin/env bash
# Builds Intel HEXL 1.2.6 and installs it into third_party/hexl, where both
# CMake files of this repository look first. HEXL picks its kernels for the
# machine it is built on, so run this on the machine that runs the benchmarks.
#   scripts/get_hexl.sh [jobs]
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
jobs="${1:-$(nproc 2>/dev/null || echo 4)}"
src="$root/third_party/hexl-src"
if [ ! -d "$src" ]; then
  git clone --depth 1 --branch v1.2.6 https://github.com/IntelLabs/hexl.git "$src"
fi
cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$root/third_party/hexl" \
  -DHEXL_BENCHMARK=OFF -DHEXL_TESTING=OFF -DHEXL_DOCS=OFF
cmake --build "$src/build" -j "$jobs"
cmake --install "$src/build"
echo "HEXL installed in $root/third_party/hexl"
