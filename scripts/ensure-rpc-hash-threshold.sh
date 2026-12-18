#!/usr/bin/env bash
# Patch cargo git checkout ggml-rpc for Scalattice layer-RPC hash cache:
#   HASH_THRESHOLD = 1 MiB (upstream default 10 MiB; Scalattice primes at 1 MiB)
# Soft-refreshes stale libggml-rpc.so without wiping the whole CUDA tree.
#
# Safe for release builds. Lab-only insecure LAN RPC is a separate dual gate
# (SCALATTICE_RPC_INSECURE + SCALATTICE_TEST_ALLOW_PRIVATE_WS) and is never
# enabled by this script.
set -euo pipefail
ROOT="${CARGO_HOME:-$HOME/.cargo}/git/checkouts"
if [[ ! -d "$ROOT" ]]; then
  echo "ensure-rpc-hash-threshold: no cargo git checkouts at $ROOT"
  exit 0
fi

patched_threshold=0
newest_src=0

while IFS= read -r -d '' f; do
  src_mtime=$(stat -c '%Y' "$f" 2>/dev/null || stat -f '%m' "$f")
  if [[ "$src_mtime" -gt "$newest_src" ]]; then
    newest_src=$src_mtime
  fi

  if grep -q 'HASH_THRESHOLD = 10 \* 1024 \* 1024' "$f"; then
    # Portable in-place edit: GNU sed -i breaks BSD/macOS (`sed: -i may not be used with stdin`).
    tmp="$(mktemp)"
    sed 's/HASH_THRESHOLD = 10 \* 1024 \* 1024/HASH_THRESHOLD = 1 * 1024 * 1024/' "$f" >"$tmp"
    mv "$tmp" "$f"
    echo "patched $f -> 1 MiB HASH_THRESHOLD"
    patched_threshold=1
  elif grep -q 'HASH_THRESHOLD = 1 \* 1024 \* 1024' "$f"; then
    echo "already 1 MiB: $f"
  fi
done < <(find "$ROOT" -path '*/ggml/src/ggml-rpc/ggml-rpc.cpp' -print0 2>/dev/null)

# Prefer a surgical rebuild of libggml-rpc.so (do NOT cargo-clean the whole
# llama-cpp-sys-2 CUDA tree — that costs 20+ minutes). Delete stale rpc libs and
# touch ggml-rpc.cpp so the next cargo/cmake build recompiles only RPC.
stale_rpc=0
while IFS= read -r -d '' so; do
  so_mtime=$(stat -c '%Y' "$so" 2>/dev/null || stat -f '%m' "$so")
  if [[ "$newest_src" -gt 0 && "$so_mtime" -lt "$newest_src" ]]; then
    echo "removing stale rpc backend $so"
    rm -f "$so"
    stale_rpc=1
  fi
done < <(find "${CARGO_TARGET_DIR:-target}" -name 'libggml-rpc.so*' -print0 2>/dev/null || true)

if [[ "$patched_threshold" -eq 1 || "$stale_rpc" -eq 1 ]]; then
  while IFS= read -r -d '' f; do
    touch "$f"
  done < <(find "$ROOT" -path '*/ggml/src/ggml-rpc/ggml-rpc.cpp' -print0 2>/dev/null)
  # Drop cargo fingerprint so the build script re-runs install without wiping CUDA objs.
  find "${CARGO_TARGET_DIR:-target}" -path '*llama-cpp-sys-2*' -name '.fingerprint' -prune -o \
    -name '*llama_cpp_sys_2*' -print 2>/dev/null | head -20 | while read -r p; do
      case "$p" in
        */.fingerprint/*llama-cpp-sys-2*) rm -rf "$p" 2>/dev/null || true ;;
      esac
    done
  find "${CARGO_TARGET_DIR:-target}" -type d -path '*/.fingerprint/llama-cpp-sys-2-*' -exec rm -rf {} + 2>/dev/null || true
  echo "ensure-rpc-hash-threshold: next cargo build must relink ggml-rpc (CUDA tree kept)"
fi
