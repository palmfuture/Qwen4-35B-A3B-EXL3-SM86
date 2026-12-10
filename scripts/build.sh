#!/usr/bin/env bash
# Build the patched TensorFold sm_86 native binary from upstream commit + local patch series.
set -euo pipefail
REPO_DIR="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
source "$REPO_DIR/scripts/config.sh"

PATCH_DIR="$REPO_DIR/patches"
STAMP_NAME=".qwen4-sm86-patched"
STAMP_FILE="$SRC_DIR/$STAMP_NAME"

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

shopt -s nullglob
PATCHES=("$PATCH_DIR"/[0-9][0-9][0-9][0-9]-*.patch)
shopt -u nullglob
if [[ ${#PATCHES[@]} -eq 0 ]]; then
  echo "ERROR: no numbered patches found in $PATCH_DIR" >&2
  exit 1
fi

compute_patches_sha256() {
  local line
  {
    for p in "${PATCHES[@]}"; do
      printf '%s %s\n' "$(basename "$p")" "$(sha256sum "$p" | awk '{print $1}')"
    done
  } | sha256sum | awk '{print $1}'
}

compute_status_sha256() {
  { LC_ALL=C git -C "$SRC_DIR" status --porcelain | grep -v -E "^\?\? ${STAMP_NAME//./\\.}$" || true; } \
    | sha256sum | awk '{print $1}'
}

verify_head_ref() {
  local head_sha
  head_sha="$(git -C "$SRC_DIR" rev-parse HEAD)"
  if [[ "$head_sha" != "${TF_REF}"* ]]; then
    echo "ERROR: $SRC_DIR HEAD is $head_sha, expected prefix $TF_REF." >&2
    echo "Remove $SRC_DIR or re-run with FORCE_REPATCH=1 to reset to $TF_REF and re-apply patches." >&2
    exit 1
  fi
}

apply_patch_series() {
  # Pre-check every patch before mutating the working tree.
  echo "[build.sh] Pre-checking ${#PATCHES[@]} patches against $TF_REF..."
  for p in "${PATCHES[@]}"; do
    if ! git -C "$SRC_DIR" apply --check "$p"; then
      echo "ERROR: patch pre-check failed for $(basename "$p"); working tree left untouched." >&2
      exit 1
    fi
  done

  for p in "${PATCHES[@]}"; do
    echo "[build.sh] Applying $(basename "$p")..."
    git -C "$SRC_DIR" apply "$p"
  done

  local status_sha
  status_sha="$(compute_status_sha256)"
  cat > "$STAMP_FILE" <<STAMP
tf_ref=${TF_REF}
patches_sha256=${EXPECTED_PATCHES_SHA}
status_sha256=${status_sha}
STAMP
  echo "[build.sh] Applied ${#PATCHES[@]} patches cleanly (stamp: $STAMP_FILE)."
}

EXPECTED_PATCHES_SHA="$(compute_patches_sha256)"

if [[ ! -d "$SRC_DIR/.git" ]]; then
  echo "[build.sh] Cloning $TF_REPO ($TF_REF) into $SRC_DIR..."
  git clone "$TF_REPO" "$SRC_DIR"
  git -C "$SRC_DIR" checkout "$TF_REF"
  verify_head_ref
  apply_patch_series
elif [[ "${FORCE_REPATCH:-0}" == 1 ]]; then
  echo "[build.sh] FORCE_REPATCH=1: resetting $SRC_DIR to $TF_REF and re-applying patches..."
  if ! git -C "$SRC_DIR" rev-parse --verify "${TF_REF}^{commit}" >/dev/null 2>&1; then
    git -C "$SRC_DIR" fetch origin
  fi
  git -C "$SRC_DIR" checkout -f "$TF_REF"
  git -C "$SRC_DIR" reset --hard "$TF_REF"
  git -C "$SRC_DIR" clean -fd
  verify_head_ref
  apply_patch_series
else
  verify_head_ref
  if [[ ! -f "$STAMP_FILE" ]]; then
    echo "ERROR: $SRC_DIR exists but is missing patch stamp ($STAMP_FILE)." >&2
    echo "A previous patch run may have failed partway or the tree was modified manually." >&2
    echo "Remove $SRC_DIR or re-run with FORCE_REPATCH=1 ./scripts/build.sh." >&2
    exit 1
  fi
  stamp_ref="$(awk -F= '$1=="tf_ref"{print $2}' "$STAMP_FILE")"
  stamp_patches="$(awk -F= '$1=="patches_sha256"{print $2}' "$STAMP_FILE")"
  stamp_status="$(awk -F= '$1=="status_sha256"{print $2}' "$STAMP_FILE")"
  actual_status="$(compute_status_sha256)"
  if [[ "$stamp_ref" != "$TF_REF" || "$stamp_patches" != "$EXPECTED_PATCHES_SHA" ]]; then
    echo "ERROR: patch stamp mismatch in $STAMP_FILE (ref=${stamp_ref} vs ${TF_REF}, patches=${stamp_patches} vs ${EXPECTED_PATCHES_SHA})." >&2
    echo "Remove $SRC_DIR or re-run with FORCE_REPATCH=1 ./scripts/build.sh." >&2
    exit 1
  fi
  if [[ -z "$stamp_status" || "$stamp_status" != "$actual_status" ]]; then
    echo "ERROR: git status in $SRC_DIR does not match expected patched state ($actual_status vs $stamp_status)." >&2
    echo "Remove $SRC_DIR or re-run with FORCE_REPATCH=1 ./scripts/build.sh." >&2
    exit 1
  fi
  echo "[build.sh] Verified $SRC_DIR @ $TF_REF (stamp matches ${#PATCHES[@]} patches)."
fi

echo "[build.sh] Building tensorfold-native for sm_${SM} using $ZIG_BIN + $NVCC_BIN..."
cd "$SRC_DIR"
"$ZIG_BIN" build -Dgpu="sm_${SM}" -Dnvcc="$NVCC_BIN"
ls -lh "$SRC_DIR/zig-out/native/bin/tensorfold-native"
