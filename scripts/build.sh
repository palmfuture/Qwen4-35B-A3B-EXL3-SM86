#!/usr/bin/env bash
# Build the patched TensorFold sm_86 native binary from upstream commit + local patch series.
set -euo pipefail
REPO_DIR="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
source "$REPO_DIR/scripts/config.sh"

PATCH_DIR="$REPO_DIR/patches"

if [[ -z "${ZIG_BIN:-}" ]]; then
  if command -v zig >/dev/null 2>&1; then
    ZIG_BIN="$(command -v zig)"
  else
    echo "ERROR: zig not found in PATH (set ZIG_BIN=/path/to/zig)" >&2
    exit 1
  fi
fi

if [[ -z "${NVCC_BIN:-}" ]]; then
  if command -v nvcc >/dev/null 2>&1; then
    NVCC_BIN="$(command -v nvcc)"
  elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
    NVCC_BIN="/usr/local/cuda/bin/nvcc"
  else
    echo "ERROR: nvcc not found in PATH or /usr/local/cuda/bin/nvcc (set NVCC_BIN=...)" >&2
    exit 1
  fi
fi

if [[ ! -d "$SRC_DIR/.git" ]]; then
  echo "[build.sh] Cloning $TF_REPO ($TF_REF) into $SRC_DIR..."
  git clone "$TF_REPO" "$SRC_DIR"
  git -C "$SRC_DIR" checkout "$TF_REF"
  shopt -s nullglob
  PATCHES=("$PATCH_DIR"/[0-9][0-9][0-9][0-9]-*.patch)
  shopt -u nullglob
  if [[ ${#PATCHES[@]} -eq 0 ]]; then
    echo "ERROR: no numbered patches found in $PATCH_DIR" >&2
    exit 1
  fi
  for p in "${PATCHES[@]}"; do
    echo "[build.sh] Applying $(basename "$p")..."
    git -C "$SRC_DIR" apply "$p"
  done
fi

echo "[build.sh] Building tensorfold-native for sm_${SM} using $ZIG_BIN + $NVCC_BIN..."
cd "$SRC_DIR"
"$ZIG_BIN" build -Dgpu="sm_${SM}" -Dnvcc="$NVCC_BIN"
ls -lh "$SRC_DIR/zig-out/native/bin/tensorfold-native"
