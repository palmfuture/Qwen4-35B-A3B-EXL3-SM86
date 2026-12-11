#!/usr/bin/env bash
# Shared configuration for Qwen4-35B-A3B-EXL3-SM86 (v1.1, patched TensorFold for sm_86, 2 or 4 GPUs).
# Override via environment variables or a local .env file (CLI env vars always win over .env).
_ENV_FILE="$(dirname "${BASH_SOURCE[0]}")/../.env"
if [[ -f "$_ENV_FILE" ]]; then
  declare -A _CALLER_ENV=()
  while IFS= read -r _k; do
    [[ "$_k" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    case "$_k" in
      _*|BASH*|EUID|UID|PPID|SHLVL|PWD|OLDPWD|IFS|OPTIND|OPTARG|HOSTNAME|HOSTTYPE|OSTYPE|MACHTYPE|SHELLOPTS|BASHOPTS) continue ;;
    esac
    _CALLER_ENV["$_k"]="${!_k}"
  done < <(compgen -e)
  # shellcheck disable=SC1090
  source "$_ENV_FILE"
  for _k in "${!_CALLER_ENV[@]}"; do
    printf -v "$_k" '%s' "${_CALLER_ENV[$_k]}" 2>/dev/null || true
  done
  unset _CALLER_ENV _k
fi
unset _ENV_FILE

TF_REPO="${TF_REPO:-https://github.com/ashhart/TensorFold.git}"
TF_REF="${TF_REF:-d0a52a25}"
SM="${SM:-86}"

# Native binary and shared libraries built by ./scripts/build.sh
SRC_DIR="${SRC_DIR:-$HOME/tensorfold-qwen4}"
TF_BIN="${TF_BIN:-$SRC_DIR/zig-out/native/bin/tensorfold-native}"
TF_LIB="${TF_LIB:-$SRC_DIR/zig-out/native/lib}"
# Optional: directory containing a P2P-enabled libcuda.so.1. Set P2P_LIB
# explicitly (e.g. in .env); no personal paths are probed by default.
P2P_LIB="${P2P_LIB:-}"

# Model variant: 3.5 or 4.0 (or set MODEL_DIR explicitly)
BPW="${BPW:-3.5}"
if [[ -z "${MODEL_DIR:-}" ]]; then
  case "$BPW" in
    3.5|3.50) _mname="Qwen4-35B-A3B-EXL3-3.5bpw" ;;
    4|4.0|4.00) _mname="Qwen4-35B-A3B-EXL3-4.0bpw" ;;
    *) echo "ERROR: BPW must be 3.5 or 4.0 (or set MODEL_DIR)" >&2; exit 1 ;;
  esac
  if [[ -f "$HOME/models/$_mname/config.json" ]]; then
    MODEL_DIR="$HOME/models/$_mname"
  elif [[ -f "$HOME/quantize-work/$_mname/config.json" ]]; then
    MODEL_DIR="$HOME/quantize-work/$_mname"
  else
    MODEL_DIR="$HOME/models/$_mname"
  fi
fi

# Multi-GPU layout: 2 cards (e.g. 0,1) or 4 cards (e.g. 0,1,2,3)
RANKS="${RANKS:-4}"
if [[ -z "${GPUS:-}" ]]; then
  case "$RANKS" in
    1) GPUS="0" ;;
    2) GPUS="0,1" ;;
    4) GPUS="0,1,2,3" ;;
    *) echo "ERROR: set GPUS explicitly for RANKS=$RANKS" >&2; exit 1 ;;
  esac
fi

# Qwen4 CUDA Vision (~0.95 GiB on GPU 0 via host-backed slots + per-image capPatches; enabled by default on 4-card setups)
if [[ -z "${VISION:-}" ]]; then
  case "$RANKS" in
    4) VISION="1" ;;
    *) VISION="0" ;;
  esac
fi
VISION_IMAGE_TOKENS="${VISION_IMAGE_TOKENS:-24576}"
VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-48}"
VISION_IMAGE_SHARE="${VISION_IMAGE_SHARE:-fixed}"

# Native ThaiGuardV2.3 logits guard (1=on, 0=off)
THAI_GUARD="${THAI_GUARD:-${TF_THAI_GUARD:-1}}"

# Routed expert split (256 experts total) balanced per RANKS, BPW, and VISION
if [[ -z "${SPLIT:-}" ]]; then
  case "${RANKS}:${BPW}:${VISION}" in
    2:3.5:*|2:3.50:*) SPLIT="100,156" ;;
    2:4:*|2:4.0:*|2:4.00:*) SPLIT="104,152" ;;
    4:3.5:1|4:3.50:1) SPLIT="20,79,79,78" ;;
    4:4:1|4:4.0:1|4:4.00:1) SPLIT="28,76,76,76" ;;
    4:3.5:*|4:3.50:*) SPLIT="32,75,75,74" ;;
    4:4:*|4:4.0:*|4:4.00:*) SPLIT="36,74,73,73" ;;
    2:*) SPLIT="100,156" ;;
    4:*:1) SPLIT="20,79,79,78" ;;
    4:*) SPLIT="32,75,75,74" ;;
    *) SPLIT="" ;;
  esac
fi

SERVED_NAME="${SERVED_NAME:-Qwen4-35B-A3B-EXL3-${BPW}bpw}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8899}"
TENSORFOLD_API_KEY="${TENSORFOLD_API_KEY:-}"
TENSORFOLD_API_KEY_FILE="${TENSORFOLD_API_KEY_FILE:-}"
METRICS_OPEN="${METRICS_OPEN:-0}"
if [[ -z "${CONTEXT:-}" ]]; then
  case "${RANKS}:${BPW}" in
    2:3.5|2:3.50) CONTEXT="65536" ;;
    2:4|2:4.0|2:4.00) CONTEXT="32768" ;;
    4:*) CONTEXT="524288" ;;
    *) CONTEXT="65536" ;;
  esac
fi
if [[ -z "${PARALLEL:-}" ]]; then
  case "${RANKS}:${BPW}" in
    2:3.5|2:3.50) PARALLEL="4" ;;
    2:4|2:4.0|2:4.00) PARALLEL="2" ;;
    2:*) PARALLEL="2" ;;
    4:*) PARALLEL="8" ;;
    *) PARALLEL="4" ;;
  esac
fi
MAX_TOKENS="${MAX_TOKENS:-32768}"
DRAFTER="${DRAFTER:-mtp}" # mtp or off
DRAFTER_DIR="${DRAFTER_DIR:-}"
THINKING="${THINKING:-1}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.8}"
TOP_K="${TOP_K:-20}"
LOOP_GUARD="${LOOP_GUARD:-1}"
RESERVE_GIB="${RESERVE_GIB:-0.5}"
WINDOW="${WINDOW:-1024}"
ROLLBACK="${ROLLBACK:-5}"
DENSE_W8="${DENSE_W8:-1}"
P2P_KV="${P2P_KV:-1}"
DIRECT_PARTIAL="${DIRECT_PARTIAL:-1}"
MTP_DRAFTS="${MTP_DRAFTS:-5}"
MTP_MULTI="${MTP_MULTI:-1}"
MTP_ADAPTIVE="${MTP_ADAPTIVE:-${TF_QWEN4_MTP_ADAPTIVE:-1}}"
MTP_ADAPTIVE_CAPS="${MTP_ADAPTIVE_CAPS:-${TF_QWEN4_MTP_ADAPTIVE_CAPS:-5,4,3,3}}"
KV_DTYPE="${KV_DTYPE:-${TF_QWEN4_KV_DTYPE:-nvfp4}}"
KV_PAGES="${KV_PAGES:-${TF_QWEN4_KV_PAGES:-256}}"
KV_RESERVE_MIB="${KV_RESERVE_MIB:-${TF_QWEN4_KV_RESERVE_MIB:-}}"
if [[ -z "$KV_RESERVE_MIB" ]]; then
  case "${RANKS}:${BPW}" in
    2:3.5|2:3.50) KV_RESERVE_MIB="700" ;;
    2:4|2:4.0|2:4.00) KV_RESERVE_MIB="500" ;;
    4:*) KV_RESERVE_MIB="800" ;;
    *) KV_RESERVE_MIB="800" ;;
  esac
fi
REPL_HC="${REPL_HC:-${TF_QWEN4_REPL_HC:-}}"
if [[ -z "$REPL_HC" ]]; then
  case "${RANKS}:${BPW}" in
    2:4|2:4.0|2:4.00) REPL_HC="0" ;;
    *) REPL_HC="" ;;
  esac
fi
CUDA_GRAPH="${CUDA_GRAPH:-${TF_QWEN4_CUDA_GRAPH:-1}}"
TP="${TP:-${TF_QWEN4_TP:-1}}"
TP_HC="${TP_HC:-${TF_QWEN4_TP_HC:-}}"
LOCAL_KV="${LOCAL_KV:-${TF_QWEN4_LOCAL_KV:-}}"
P2P_DMA="${P2P_DMA:-${TF_QWEN4_P2P_DMA:-1}}"
HC_W8="${HC_W8:-${TF_QWEN4_HC_W8:-1}}"
if [[ -z "${PROMPT_CACHE_GIB:-}" ]]; then
  case "$RANKS" in
    4) PROMPT_CACHE_GIB="8" ;;
    *) PROMPT_CACHE_GIB="4" ;;
  esac
fi
PREFILL_ORDER="${PREFILL_ORDER:-${TENSORFOLD_PREFILL_ORDER:-srpt}}"
COMPACT_R0_VRAM="${COMPACT_R0_VRAM:-${TF_QWEN4_COMPACT_R0_VRAM:-1}}"
P2P_KV_BALANCED="${P2P_KV_BALANCED:-${TF_QWEN4_P2P_KV_BALANCED:-1}}"
UNIFIED_IDX="${UNIFIED_IDX:-${TF_QWEN4_UNIFIED_IDX:-1}}"
DIST_QSA="${DIST_QSA:-${TF_QWEN4_DIST_QSA:-1}}"
GRAPH_BKT_STEP="${GRAPH_BKT_STEP:-${TF_QWEN4_GRAPH_BKT_STEP:-65536}}"
BATCH_QSA_EAGER="${BATCH_QSA_EAGER:-${TF_QWEN4_BATCH_QSA_EAGER:-1}}"
BATCH_SAMPLE="${BATCH_SAMPLE:-${TF_QWEN4_BATCH_SAMPLE:-1}}"
PROFILE="${PROFILE:-0}"
PIDFILE="${PIDFILE:-/tmp/qwen4-exl3-tf-${PORT}.pid}"
LOGFILE="${LOGFILE:-/tmp/qwen4-exl3-tf-${PORT}.log}"
