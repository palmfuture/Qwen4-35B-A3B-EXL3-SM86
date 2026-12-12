#!/usr/bin/env bash
# Serve Qwen4-35B-A3B EXL3 (3.5 or 4.0 bpw) with patched TensorFold (v1.1) on sm_86 (2 or 4 GPUs).
# Usage:
#   ./start.sh                            4x 3060, 3.5 bpw, 512K ctx x par=8, Vision ON, Prefix Cache 8 GiB, Adaptive MTP (k=1..5)
#   BPW=4.0 ./start.sh                    4x 3060, 4.0 bpw, 512K ctx x par=8, Vision ON, Prefix Cache 8 GiB, Adaptive MTP (k=1..5)
#   VISION=0 PROMPT_CACHE_GIB=0 ./start.sh  4x 3060 text-only max KV pool (1.13M @ 3.5bpw / 965K @ 4.0bpw)
#   RANKS=2 BPW=3.5 ./start.sh            2x 3060 (24 GiB VRAM), 64K ctx x par=4, 89.6K Shared Paged NVFP4 KV
#   RANKS=2 BPW=4.0 ./start.sh            2x 3060 (24 GiB VRAM), 32K ctx x par=2, 55.5K Shared Paged NVFP4 KV
#   HOST=0.0.0.0 TENSORFOLD_API_KEY=... ./start.sh  expose on LAN with API key authentication
#   DRY_RUN=1 ./start.sh                  print launch command only
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

[[ -x "$TF_BIN" ]] || { echo "ERROR: TF_BIN not found or not executable: $TF_BIN (run ./scripts/build.sh first)" >&2; exit 1; }
[[ -f "$MODEL_DIR/config.json" ]] || { echo "ERROR: MODEL_DIR missing config.json: $MODEL_DIR" >&2; exit 1; }

PRIMARY_DEV="${GPUS%%,*}"
ARGS=(
  serve "$MODEL_DIR"
  --name "$SERVED_NAME"
  --host "$HOST"
  --port "$PORT"
  --backend cuda
  --device "$PRIMARY_DEV"
  --context "$CONTEXT"
  --parallel "$PARALLEL"
  --max-tokens "$MAX_TOKENS"
  --temperature "$TEMPERATURE"
  --top-p "$TOP_P"
  --top-k "$TOP_K"
)
[[ "${METRICS_OPEN:-0}" == 1 ]] && ARGS+=(--metrics-open)
[[ -n "${TENSORFOLD_API_KEY:-}" ]] && ARGS+=(--api-key "$TENSORFOLD_API_KEY")
[[ -n "${TENSORFOLD_API_KEY_FILE:-}" ]] && ARGS+=(--api-key-file "$TENSORFOLD_API_KEY_FILE")
[[ -n "$PROMPT_CACHE_GIB" ]] && ARGS+=(--prompt-cache-gib "$PROMPT_CACHE_GIB")
[[ "$THINKING" == 1 ]] && ARGS+=(--thinking) || ARGS+=(--no-thinking)
[[ "$LOOP_GUARD" == 1 ]] && ARGS+=(--loop-guard --loop-guard-stop)
if [[ "${VISION:-0}" == 1 ]]; then
  ARGS+=(--vision --vision-image-tokens "$VISION_IMAGE_TOKENS" --vision-max-images "$VISION_MAX_IMAGES" --vision-image-share "$VISION_IMAGE_SHARE")
fi
case "$DRAFTER" in
  off) ARGS+=(--no-drafts) ;;
  mtp) ;; # TensorFold loads the checkpoint MTP head automatically unless --no-drafts is passed
  dflash2) ARGS+=(--drafter "$DRAFTER_DIR") ;;
  *) echo "ERROR: DRAFTER must be mtp, dflash2, or off" >&2; exit 1 ;;
esac

LIBS="$TF_LIB"
if [[ -n "$P2P_LIB" && -e "$P2P_LIB/libcuda.so.1" ]]; then
  LIBS="$P2P_LIB:$LIBS"
fi
LIBS="$LIBS:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"

ENV_CMD=(
  env
  LD_LIBRARY_PATH="$LIBS"
  NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}"
  NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
  TF_QWEN4_CUDA_EXL3=1
  TF_PLE_READAHEAD=1
  TENSORFOLD_MEMORY_RESERVE_GIB="$RESERVE_GIB"
  TF_QWEN4_EXL3_DENSE_W8="$DENSE_W8"
  TF_QWEN4_P2P_KV="$P2P_KV"
  TF_QWEN4_EXL3_DIRECT_PARTIAL="$DIRECT_PARTIAL"
  TF_QWEN4_MTP_MULTI="$MTP_MULTI"
  TF_QWEN4_KV_DTYPE="$KV_DTYPE"
  TF_QWEN4_CUDA_GRAPH="$CUDA_GRAPH"
  TF_QWEN4_TP="$TP"
  TF_QWEN4_P2P_DMA="$P2P_DMA"
  TF_QWEN4_HC_W8="$HC_W8"
  TF_THAI_GUARD="$THAI_GUARD"
)
[[ -n "$WINDOW" ]] && ENV_CMD+=(TF_QWEN4_WINDOW="$WINDOW")
[[ -n "$ROLLBACK" ]] && ENV_CMD+=(TF_QWEN4_ROLLBACK="$ROLLBACK")
[[ -n "$MTP_DRAFTS" ]] && ENV_CMD+=(TF_QWEN4_MTP_DRAFTS="$MTP_DRAFTS")
[[ -n "${MTP_ADAPTIVE:-}" ]] && ENV_CMD+=(TF_QWEN4_MTP_ADAPTIVE="$MTP_ADAPTIVE")
[[ -n "${MTP_ADAPTIVE_CAPS:-}" ]] && ENV_CMD+=(TF_QWEN4_MTP_ADAPTIVE_CAPS="$MTP_ADAPTIVE_CAPS")
[[ -n "${PREFILL_ORDER:-}" ]] && ENV_CMD+=(TENSORFOLD_PREFILL_ORDER="$PREFILL_ORDER")
[[ -n "${COMPACT_R0_VRAM:-}" ]] && ENV_CMD+=(TF_QWEN4_COMPACT_R0_VRAM="$COMPACT_R0_VRAM")
[[ -n "${P2P_KV_BALANCED:-}" ]] && ENV_CMD+=(TF_QWEN4_P2P_KV_BALANCED="$P2P_KV_BALANCED")
[[ -n "${UNIFIED_IDX:-}" ]] && ENV_CMD+=(TF_QWEN4_UNIFIED_IDX="$UNIFIED_IDX")
[[ -n "${DIST_QSA:-}" ]] && ENV_CMD+=(TF_QWEN4_DIST_QSA="$DIST_QSA")
[[ -n "${GRAPH_BKT_STEP:-}" ]] && ENV_CMD+=(TF_QWEN4_GRAPH_BKT_STEP="$GRAPH_BKT_STEP")
[[ -n "${BATCH_QSA_EAGER:-}" ]] && ENV_CMD+=(TF_QWEN4_BATCH_QSA_EAGER="$BATCH_QSA_EAGER")
[[ -n "${BATCH_SAMPLE:-}" ]] && ENV_CMD+=(TF_QWEN4_BATCH_SAMPLE="$BATCH_SAMPLE")
[[ -n "$TP_HC" ]] && ENV_CMD+=(TF_QWEN4_TP_HC="$TP_HC")
[[ -n "${REPL_HC:-}" ]] && ENV_CMD+=(TF_QWEN4_REPL_HC="$REPL_HC")
[[ -n "$LOCAL_KV" ]] && ENV_CMD+=(TF_QWEN4_LOCAL_KV="$LOCAL_KV")
if [[ "$RANKS" -gt 1 ]]; then
  ENV_CMD+=(TF_QWEN4_EXL3_GPUS="$GPUS")
  [[ -n "$SPLIT" ]] && ENV_CMD+=(TF_QWEN4_EXL3_SPLIT="$SPLIT")
fi
[[ -n "${NCCL_PROTO:-}" ]] && ENV_CMD+=(NCCL_PROTO="$NCCL_PROTO")
[[ -n "${TF_QWEN4_QSA_Q8_SPARSE:-}" ]] && ENV_CMD+=(TF_QWEN4_QSA_Q8_SPARSE="$TF_QWEN4_QSA_Q8_SPARSE")
[[ -n "${TF_QWEN4_QSA_NCH:-}" ]] && ENV_CMD+=(TF_QWEN4_QSA_NCH="$TF_QWEN4_QSA_NCH")
[[ -n "${KV_PAGES:-}" ]] && ENV_CMD+=(TF_QWEN4_KV_PAGES="$KV_PAGES")
[[ -n "${TF_QWEN4_KV_POOL_PAGES:-}" ]] && ENV_CMD+=(TF_QWEN4_KV_POOL_PAGES="$TF_QWEN4_KV_POOL_PAGES")
[[ -n "${KV_RESERVE_MIB:-}" ]] && ENV_CMD+=(TF_QWEN4_KV_RESERVE_MIB="$KV_RESERVE_MIB")
[[ "$PROFILE" != 0 ]] && ENV_CMD+=(TF_QWEN4_PROFILE="$PROFILE")

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf "%q " "${ENV_CMD[@]}" "$TF_BIN" "${ARGS[@]}" "$@"
  echo
  exit 0
fi

if [[ "$HOST" != "127.0.0.1" && "$HOST" != "localhost" && "$HOST" != "::1" && -z "${TENSORFOLD_API_KEY:-}" && -z "${TENSORFOLD_API_KEY_FILE:-}" ]]; then
  echo "[start.sh] WARNING: binding HOST=$HOST without TENSORFOLD_API_KEY or TENSORFOLD_API_KEY_FILE; API is unauthenticated on this interface." >&2
fi

./stop.sh >/dev/null 2>&1 || true
nohup "${ENV_CMD[@]}" "$TF_BIN" "${ARGS[@]}" "$@" > "$LOGFILE" 2>&1 </dev/null &
echo $! > "$PIDFILE"
echo "[start.sh] PID=$(cat "$PIDFILE") host=$HOST port=$PORT ranks=$RANKS gpus=$GPUS split=$SPLIT bpw=$BPW kv=$KV_DTYPE(pages=${KV_PAGES:-0},res=${KV_RESERVE_MIB:-def}) ctx=$CONTEXT par=$PARALLEL win=$WINDOW rb=$ROLLBACK vision=$VISION guard=$THAI_GUARD pcache=${PROMPT_CACHE_GIB}G drafter=$DRAFTER:$MTP_DRAFTS(adapt=${MTP_ADAPTIVE:-0}) auth=$([[ -n "${TENSORFOLD_API_KEY:-}${TENSORFOLD_API_KEY_FILE:-}" ]] && echo on || echo off) log=$LOGFILE"

case "$HOST" in
  ""|0.0.0.0) PROBE_HOST="127.0.0.1" ;;
  ::) PROBE_HOST="[::1]" ;;
  *:*) PROBE_HOST="[$HOST]" ;;
  *) PROBE_HOST="$HOST" ;;
esac

for i in $(seq 1 180); do
  if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "[start.sh] ERROR: process exited early. Tail of $LOGFILE:" >&2
    tail -n 40 "$LOGFILE" >&2
    exit 1
  fi
  if curl -sf "http://${PROBE_HOST}:${PORT}/health" >/dev/null 2>&1; then
    echo "[start.sh] READY on http://${PROBE_HOST}:${PORT} (${i}s)"
    exit 0
  fi
  sleep 1
done

echo "[start.sh] ERROR: timed out waiting for http://${PROBE_HOST}:${PORT}/health" >&2
tail -n 40 "$LOGFILE" >&2
exit 1
