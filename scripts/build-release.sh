#!/usr/bin/env bash
# Build and package scalattice-agent for one Linux target (same output as CI).
#
# Usage:
#   ./scripts/build-release.sh                          # x86_64, gpu features
#   ./scripts/build-release.sh aarch64-unknown-linux-gnu arm-gpu
#
# Requires: rust stable, CUDA 12.6 dev libs, Vulkan/glslc, patchelf (see release.yml).
set -euo pipefail

cd "$(dirname "$0")/.."

TARGET="${1:-x86_64-unknown-linux-gnu}"
FEATURES="${2:-}"
NO_DEFAULT="false"

case "$TARGET" in
  x86_64-unknown-linux-gnu)
    FEATURES="${FEATURES:-gpu}"
    NO_DEFAULT="false"
    ;;
  aarch64-unknown-linux-gnu)
    FEATURES="${FEATURES:-arm-gpu}"
    NO_DEFAULT="true"
    ;;
  *)
    echo "Unsupported target: $TARGET" >&2
    echo "Use x86_64-unknown-linux-gnu or aarch64-unknown-linux-gnu" >&2
    exit 1
    ;;
esac

if ! command -v cargo >/dev/null 2>&1; then
  echo "cargo not found; install Rust stable: https://rustup.rs" >&2
  exit 1
fi

chmod +x scripts/assert-prod-safe.sh
scripts/assert-prod-safe.sh

if [[ ! -f Cargo.lock ]]; then
  echo "==> Generating Cargo.lock (commit this file; it keeps CI cache warm)"
  cargo generate-lockfile
fi

rustup target add "$TARGET" >/dev/null 2>&1 || true

args=(build --locked --release --target "$TARGET")
if [[ "$NO_DEFAULT" == "true" ]]; then
  args+=(--no-default-features)
fi
args+=(--features "$FEATURES")

echo "==> cargo ${args[*]}"
echo "    (llama.cpp + CUDA/Vulkan dominate build time; clap is seconds, not an hour)"
export CARGO_INCREMENTAL="${CARGO_INCREMENTAL:-0}"
export CUDA_PATH="${CUDA_PATH:-/usr/local/cuda-12.6}"
if [[ -n "${VULKAN_SDK:-}" ]]; then
  export CMAKE_PREFIX_PATH="${CMAKE_PREFIX_PATH:-${VULKAN_SDK}:/usr}"
  export Vulkan_GLSLC_EXECUTABLE="${Vulkan_GLSLC_EXECUTABLE:-${VULKAN_SDK}/bin/glslc}"
  export PATH="${VULKAN_SDK}/bin:${PATH}"
  export LD_LIBRARY_PATH="${VULKAN_SDK}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
else
  export CMAKE_PREFIX_PATH="${CMAKE_PREFIX_PATH:-/usr}"
  export Vulkan_GLSLC_EXECUTABLE="${Vulkan_GLSLC_EXECUTABLE:-/usr/bin/glslc}"
fi

NVCC="${CUDA_PATH}/bin/nvcc"
if [[ ! -x "$NVCC" ]]; then
  cat >&2 <<EOF
CUDA toolkit not found at ${CUDA_PATH}/bin/nvcc

Install CUDA 12.6 dev packages (prefer Ubuntu 22.04 for glibc 2.35 ABI), then re-run:

  cd /tmp
  wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
  sudo dpkg -i cuda-keyring_1.1-1_all.deb
  sudo apt-get update
  sudo apt-get install -y --no-install-recommends \\
    cuda-nvcc-12-6 cuda-cudart-dev-12-6 cuda-nvrtc-dev-12-6 \\
    cuda-cccl-12-6 libcublas-dev-12-6 libcurand-dev-12-6
  /usr/local/cuda-12.6/bin/nvcc --version

Or set CUDA_PATH if nvcc is installed elsewhere.
EOF
  exit 1
fi
export PATH="${CUDA_PATH}/bin:${PATH}"

# Cross-machine shard fabric needs ggml-rpc (CMake default is OFF).
export GGML_RPC="${GGML_RPC:-ON}"
while IFS= read -r -d '' cache; do
  if grep -q '^GGML_RPC:BOOL=OFF' "$cache" 2>/dev/null; then
    echo "==> cleared llama.cpp cache with GGML_RPC=OFF"
    rm -rf "$(dirname "$cache")"
  fi
done < <(find "${CARGO_TARGET_DIR:-target}" -path '*llama-cpp-sys-2*/out/build/CMakeCache.txt' -print0 2>/dev/null)
chmod +x scripts/ensure-rpc-hash-threshold.sh
scripts/ensure-rpc-hash-threshold.sh

# llama-cpp-sys-2 0.1.154 hard_links shared libs into the profile dir and panics
# on AlreadyExists when rust-cache leaves soname stubs behind (broken symlinks
# make Path::exists() false, then hard_link EEXIST). See utilityai/llama-cpp-rs#896.
#
# Cargo ≥1.100 nests OUT_DIR as build/<crate>/<hash>/out, so get_cargo_target_dir's
# nth(3) resolves to profile/build (not profile). hard_link then needs build/deps.
PROFILE="target/${TARGET}/release"
mkdir -p "${PROFILE}/deps" "${PROFILE}/build/deps"
rm -f \
  "${PROFILE}"/libggml*.so* \
  "${PROFILE}"/libllama*.so* \
  "${PROFILE}"/libmtmd*.so* \
  "${PROFILE}/deps"/libggml*.so* \
  "${PROFILE}/deps"/libllama*.so* \
  "${PROFILE}/deps"/libmtmd*.so* \
  "${PROFILE}/build"/libggml*.so* \
  "${PROFILE}/build"/libllama*.so* \
  "${PROFILE}/build"/libmtmd*.so* \
  "${PROFILE}/build/deps"/libggml*.so* \
  "${PROFILE}/build/deps"/libllama*.so* \
  "${PROFILE}/build/deps"/libmtmd*.so* \
  2>/dev/null || true

cargo "${args[@]}"

RELEASE="target/${TARGET}/release"
BIN="${RELEASE}/scalattice-agent"
UPDATER="${RELEASE}/scalattice-updater"

if [[ ! -x "$BIN" ]]; then
  echo "Missing binary: $BIN" >&2
  exit 1
fi

if [[ ! -x "$UPDATER" ]]; then
  echo "Missing updater binary: $UPDATER" >&2
  exit 1
fi

scripts/prune-cargo-target.sh

mkdir -p dist
cp "$BIN" dist/scalattice-agent
cp "$UPDATER" dist/scalattice-updater
chmod +x scripts/bundle-release-libs.sh scripts/build-stable-diffusion.sh scripts/build-tts.sh
scripts/bundle-release-libs.sh dist/scalattice-agent dist "${RELEASE}"

# Image engine (stable-diffusion.cpp) and the speech engine (llama-tts).
# They sit beside the agent the way ggml backends do, and are not linked into it.
scripts/build-stable-diffusion.sh
scripts/build-tts.sh
rm -rf dist/sd dist/tts
mkdir -p dist/sd dist/tts
cp -a native/sd/out/. dist/sd/
cp -a native/tts/out/. dist/tts/

ARCHIVE="dist/scalattice-agent-${TARGET}.tar.gz"
tar_items=(scalattice-agent scalattice-updater)
[[ -d dist/lib ]] && tar_items+=(lib)
tar_items+=(sd tts)
tar -czf "$ARCHIVE" -C dist "${tar_items[@]}"

echo ""
echo "==> Built ${ARCHIVE}"
tar -tzf "$ARCHIVE"
echo ""
echo "==> dynamic deps (host driver libs should stay external)"
ldd dist/scalattice-agent || true
