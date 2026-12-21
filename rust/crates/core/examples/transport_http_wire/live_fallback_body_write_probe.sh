#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Drive the live production-fallback body witness.
#
# Runs `live_fallback_body_write` once per (fragments, run) under strace, so the
# raw write/writev returns and EAGAIN positions are retained next to the exact
# bytes the slow receiver accepted. Each case directory is self-describing:
#
#   s<fragments>_cap<cap>/run<n>/
#     client.log          key=value line written by the sending process
#     client.strace       write/writev trace of the SENDING process only
#     received.bin        exact HTTP request bytes the receiver got
#     expected_body.bin   independent oracle body (assembled from the value tree)
#     server.log          listen address, head length, declared Content-Length
#
# The receiver is a separate process (`--serve`), so the robust response write
# never appears in the sender's trace.
#
# `cap` is the AIPERF_BODY_MAX_SLICES budget for the sweep: `default` leaves the
# variable unset (production default 63); a number sets it explicitly.
#
# Usage:
#   live_fallback_body_write_probe.sh <binary> <out-dir> [fragments...]
#
# <out-dir> must not exist: retained evidence is append-only, so a sweep never
# writes into an existing tree and every case directory is created exclusively.

set -uo pipefail

BIN=${1:?usage: live_fallback_body_write_probe.sh <binary> <out-dir> [fragments...]}
OUT_DIR=${2:?usage: live_fallback_body_write_probe.sh <binary> <out-dir> [fragments...]}
shift 2 || true

FRAGMENTS=("$@")
if [ ${#FRAGMENTS[@]} -eq 0 ]; then
  FRAGMENTS=(63 64 65 128)
fi
RUNS=${RUNS:-3}
MESSAGE_BYTES=${MESSAGE_BYTES:-65536}
READ_CHUNK=${READ_CHUNK:-16384}
READ_DELAY_US=${READ_DELAY_US:-2000}
CASE_TIMEOUT_MS=${CASE_TIMEOUT_MS:-180000}
BUILD_COMMIT=${BUILD_COMMIT:-unknown}
# Empty means "leave AIPERF_BODY_MAX_SLICES unset" (production default).
MAX_SLICES=${MAX_SLICES:-}
CAP_LABEL=${CAP_LABEL:-default}
# The hypothesis this sweep tests for the non-control fragments, and the
# low-count control that must stay vectored in every sweep. Declared before the
# run and checked by the analyzer, so the two sweeps together discriminate a
# budget-driven collapse from an unconditional one.
EXPECT=${EXPECT:-wire}
CONTROL_FRAGMENTS=${CONTROL_FRAGMENTS:-1}
if [ -n "$MAX_SLICES" ]; then
  CAP_LABEL=$MAX_SLICES
  export AIPERF_BODY_MAX_SLICES="$MAX_SLICES"
else
  unset AIPERF_BODY_MAX_SLICES
fi

positive_int() {
  case "$1" in
    ''|*[!0-9]*|0) return 1 ;;
    *) return 0 ;;
  esac
}

for value in "$RUNS" "$MESSAGE_BYTES" "$READ_CHUNK" "$CASE_TIMEOUT_MS"; do
  if ! positive_int "$value"; then
    echo "expected a positive integer, got '$value'" >&2
    exit 2
  fi
done

for fragments in "${FRAGMENTS[@]}"; do
  if ! positive_int "$fragments"; then
    echo "fragments must be positive integers, got '$fragments'" >&2
    exit 2
  fi
done
duplicate_fragments=$(printf '%s\n' "${FRAGMENTS[@]}" | sort -n | uniq -d)
if [ -n "$duplicate_fragments" ]; then
  echo "duplicate fragment arguments would revisit one case: $duplicate_fragments" >&2
  exit 2
fi

# Retained evidence is append-only: a sweep never writes into an existing tree.
if [ -e "$OUT_DIR" ] || [ -L "$OUT_DIR" ]; then
  echo "refusing to reuse existing output directory: $OUT_DIR" >&2
  exit 2
fi

case "$BIN" in
  /*) ;;
  *) BIN=$(cd "$(dirname "$BIN")" && pwd)/$(basename "$BIN") ;;
esac
if [ ! -x "$BIN" ]; then
  echo "witness binary is not executable: $BIN" >&2
  exit 2
fi
# Resolve once in the selecting shell. A native Python -> Bash hop on Windows
# can rebuild PATH and otherwise substitute Git's incompatible strace.exe.
if ! STRACE=$(command -v strace); then
  echo "strace is required for the raw write evidence" >&2
  exit 2
fi
case "$STRACE" in
  /*|?:/*) ;;
  *) STRACE=$(cd "$(dirname "$STRACE")" && pwd)/$(basename "$STRACE") ;;
esac
if [ ! -x "$STRACE" ]; then
  echo "selected strace is not executable: $STRACE" >&2
  exit 2
fi

PYTHON=${PYTHON:-python3}
SUPPORT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/live_fallback_probe_support.py
if ! "$PYTHON" -I -c 'import sys; sys.exit(sys.version_info < (3, 11))' || [ ! -f "$SUPPORT" ]; then
  echo "Python 3.11+ and live_fallback_probe_support.py are required" >&2
  exit 2
fi
# Create parents as needed, but claim the evidence root exclusively.
mkdir -p "$(dirname "$OUT_DIR")" && mkdir "$OUT_DIR" || exit 2
metadata=$("$PYTHON" -I "$SUPPORT" provenance "$BIN") || exit 2
{
  echo "timestamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "uname=$(uname -srm)"
  echo "strace=$("$STRACE" -V 2>/dev/null | head -1)"
  echo "runs=$RUNS"
  echo "fragments=$(IFS=,; echo "${FRAGMENTS[*]}")"
  echo "message_bytes=$MESSAGE_BYTES"
  echo "read_chunk=$READ_CHUNK read_delay_us=$READ_DELAY_US"
  echo "case_timeout_ms=$CASE_TIMEOUT_MS"
  echo "max_slices=${MAX_SLICES:-default}"
  echo "expectation=$EXPECT"
  echo "control_fragments=$CONTROL_FRAGMENTS"
  echo "build_commit=$BUILD_COMMIT"
  echo "supersedes=${SUPERSEDES:-none}"
  printf '%s\n' "$metadata"
  echo "binary_path=$BIN"
} >"$OUT_DIR/provenance.txt"

SERVER_PID=""
CLIENT_PID=""
SERVER_CANCEL=""
CLIENT_CANCEL=""
# Native Windows termination does not run Python's signal handlers. Cooperate
# through per-command cancellation files instead, then wait for tree cleanup.
# Each supervisor also keeps its deadline if cancellation publication fails.
cleanup_server() {
  local pid cancel
  for cancel in "$CLIENT_CANCEL" "$SERVER_CANCEL"; do
    if [ -n "$cancel" ]; then
      (set -C; : >"$cancel") || echo "could not publish cancellation: $cancel" >&2
    fi
  done
  for pid in "$CLIENT_PID" "$SERVER_PID"; do
    if [ -n "$pid" ]; then wait "$pid" 2>/dev/null || true; fi
  done
  CLIENT_PID=""
  SERVER_PID=""
  CLIENT_CANCEL=""
  SERVER_CANCEL=""
}
trap cleanup_server EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Call only asynchronously: exec replaces that async shell, making $! the
# supervisor. A function subshell body would add a shell between them.
run_bounded() {
  local cancel=$1
  shift
  exec "$PYTHON" -I "$SUPPORT" run "$((CASE_TIMEOUT_MS / 1000 + 5))" "$BASH" "$cancel" "$@"
}

listen_address() {
  local label address rest
  # read returns failure on an unterminated line: never connect to a partially
  # published address (std::fs::write does not publish the whole file atomically).
  while read -r label address rest; do
    # Accept Windows text-mode CRLF without accepting an incomplete record.
    address=${address%$'\r'}
    if [ "$label" = LISTEN ] && [[ "$address" =~ ^127\.0\.0\.1:[0-9]+$ ]]; then
      printf '%s\n' "$address"
      return
    fi
  done <"$1" 2>/dev/null
}

run_case() {
  local fragments=$1 run=$2
  local case_dir="$OUT_DIR/s${fragments}_cap${CAP_LABEL}"
  mkdir -p "$case_dir"
  local dir="$case_dir/run${run}"
  # Exclusive create: a repeated case must fail rather than overwrite retained
  # evidence.
  if ! mkdir "$dir" 2>/dev/null; then
    echo "refusing to reuse existing case directory: $dir" >&2
    exit 3
  fi
  # The receiver is a separate process so its response write never lands in the
  # sender's trace, and it is bounded so it cannot outlive the case.
  SERVER_CANCEL="$dir/server.cancel"
  run_bounded "$SERVER_CANCEL" "$BIN" --serve 0 --out "$dir" --read-chunk "$READ_CHUNK" \
    --read-delay-us "$READ_DELAY_US" >"$dir/server.stdout" 2>&1 &
  SERVER_PID=$!
  local address=""
  local attempt
  for attempt in $(seq 1 500); do
    address=$(listen_address "$dir/server.log" 2>/dev/null || true)
    if [ -n "$address" ]; then break; fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      # Publication may have happened between the read and the liveness check.
      address=$(listen_address "$dir/server.log" 2>/dev/null || true)
      break
    fi
    sleep 0.01
  done
  if [ -z "$address" ]; then
    cleanup_server
    echo "server failed to listen for $dir" >&2
    tail -20 "$dir/server.stdout" >&2 || true
    exit 3
  fi
  CLIENT_CANCEL="$dir/client.cancel"
  run_bounded "$CLIENT_CANCEL" "$STRACE" -f -qq -y -s 0 -e trace=writev,write,sendto,sendmsg,sendmmsg \
    -o "$dir/client.strace" \
    "$BIN" --connect "$address" --fragments "$fragments" \
    --message-bytes "$MESSAGE_BYTES" --out "$dir" \
    >"$dir/stdout.log" 2>&1 &
  CLIENT_PID=$!
  wait "$CLIENT_PID"
  local rc=$?
  CLIENT_PID=""
  CLIENT_CANCEL=""
  if [ "$rc" -ne 0 ]; then
    cleanup_server
    echo "case failed: fragments=$fragments run=$run client_exit=$rc" >&2
    tail -20 "$dir/stdout.log" >&2 || true
    exit 3
  fi
  # The real receiver replies before writing received.bin and rewriting its log.
  # A successful client is NOT evidence that the receiver has finished writing.
  wait "$SERVER_PID"
  rc=$?
  SERVER_PID=""
  SERVER_CANCEL=""
  if [ "$rc" -ne 0 ]; then
    echo "case failed: fragments=$fragments run=$run server_exit=$rc" >&2
    tail -20 "$dir/server.stdout" >&2 || true
    exit 3
  fi
  if [ ! -s "$dir/received.bin" ] || [ ! -s "$dir/expected_body.bin" ]; then
    echo "case produced no evidence: $dir" >&2
    exit 3
  fi
}

for run in $(seq 1 "$RUNS"); do
  for fragments in "${FRAGMENTS[@]}"; do
    run_case "$fragments" "$run"
  done
done

echo "probe complete: $OUT_DIR (cap=$CAP_LABEL, runs=$RUNS, fragments=${FRAGMENTS[*]})"
