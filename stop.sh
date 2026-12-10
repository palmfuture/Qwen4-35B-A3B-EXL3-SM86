#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

is_tensorfold_pid() {
  local pid="$1"
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  local cmdline=""
  if [[ -r "/proc/$pid/cmdline" ]]; then
    cmdline="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
  else
    cmdline="$(ps -p "$pid" -o args= 2>/dev/null || true)"
  fi
  [[ "$cmdline" == *"tensorfold-native"* ]]
}

stop_verified_pid() {
  local pid="$1"
  if ! is_tensorfold_pid "$pid"; then
    echo "[stop.sh] Skipping PID $pid: not a running tensorfold-native process" >&2
    return 1
  fi
  kill "$pid" 2>/dev/null || true
  for _ in $(seq 1 15); do
    kill -0 "$pid" 2>/dev/null || return 0
    sleep 1
  done
  if is_tensorfold_pid "$pid"; then
    kill -9 "$pid" 2>/dev/null || true
  fi
  return 0
}

find_pids_by_port() {
  local port="$1"
  if command -v ss >/dev/null 2>&1; then
    ss -tlnp "sport = :${port}" 2>/dev/null \
      | grep -oE 'pid=[0-9]+' \
      | cut -d= -f2 \
      | sort -u
  elif command -v lsof >/dev/null 2>&1; then
    lsof -tiTCP:"${port}" -sTCP:LISTEN 2>/dev/null | sort -u
  fi
}

stopped=0
if [[ -f "$PIDFILE" ]]; then
  pid="$(cat "$PIDFILE" 2>/dev/null || true)"
  if [[ -n "$pid" ]] && is_tensorfold_pid "$pid"; then
    stop_verified_pid "$pid" && stopped=1
  elif [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    echo "[stop.sh] WARNING: PID $pid in $PIDFILE is not tensorfold-native; not killing." >&2
  fi
  rm -f "$PIDFILE"
fi

if [[ "$stopped" -eq 0 ]]; then
  while IFS= read -r pid; do
    [[ -n "$pid" ]] || continue
    if is_tensorfold_pid "$pid"; then
      echo "[stop.sh] Fallback: stopping tensorfold-native PID $pid listening on port $PORT"
      stop_verified_pid "$pid" && stopped=1
    fi
  done < <(find_pids_by_port "$PORT")
fi
