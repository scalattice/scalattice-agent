#!/usr/bin/env bash
# Fail release/CI if lab-only env knobs are baked into shipped defaults.
# Lab tooling may exist in-repo; production installs must not activate it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

fail=0
die() { printf 'assert-prod-safe: ERROR: %s\n' "$*" >&2; fail=1; }
note() { printf 'assert-prod-safe: %s\n' "$*"; }

# Hard fail: assigning these to 1/true in non-dev packaging scripts.
shopt -s nullglob
for path in scripts/*.sh scripts/*.ps1; do
  [[ -f "$path" ]] || continue
  base=$(basename "$path")
  case "$base" in
    assert-prod-safe.sh|ensure-rpc-hash-threshold.sh|dev-swap-linux.sh) continue ;;
  esac
  if grep -E 'SCALATTICE_RPC_INSECURE[[:space:]]*=[[:space:]]*1|SCALATTICE_TEST_ALLOW_PRIVATE_WS[[:space:]]*=[[:space:]]*1' "$path" >/dev/null 2>&1; then
    die "$path enables lab-only insecure/private-WS flags by default"
  fi
done
shopt -u nullglob

# Dual-gate must remain in shard_fabric (cloud WS refuses naked RPC).
if ! grep -q 'rpc_insecure_allowed' src/llm/shard_fabric.rs; then
  die 'src/llm/shard_fabric.rs missing rpc_insecure_allowed dual-gate'
fi
if ! grep -q 'SCALATTICE_TEST_ALLOW_PRIVATE_WS' src/llm/shard_fabric.rs; then
  die 'src/llm/shard_fabric.rs missing SCALATTICE_TEST_ALLOW_PRIVATE_WS gate'
fi
if ! grep -q 'scalattice.cloud' src/llm/shard_fabric.rs; then
  die 'src/llm/shard_fabric.rs missing cloud WS detection'
fi

if [[ "$fail" -ne 0 ]]; then
  exit 1
fi
note 'ok'
