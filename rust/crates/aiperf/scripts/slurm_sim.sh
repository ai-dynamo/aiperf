#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Simulate a 3-task SLURM allocation (1 controller + 2 worker groups) on loopback and drive
# a real native distributed run through `aiperf slurm run` against aiperf-mock-server.
# The generated script runs the real allocation-owned launcher. A placement-only
# srun stand-in starts ranks and captures their logs; it never mints material or
# reads the public locator to guess a controller port.
set -u
set -o pipefail
umask 077

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
BIN="${AIPERF_SLURM_SIM_BIN:-$ROOT/target/debug/aiperf}"
MOCK="$ROOT/target/debug/aiperf-mock-server"
WORK="${AIPERF_SLURM_SIM_WORK:-$(mktemp -d /tmp/aiperf-slurm-sim.XXXXXX)}"
PORT=8977
CTRL_PORT="${AIPERF_SLURM_SIM_CONTROLLER_PORT:-}"
WORKER_GROUPS="${AIPERF_SLURM_SIM_WORKER_GROUPS:-2}"
REQUESTS="${AIPERF_SLURM_SIM_REQUESTS:-40}"
MODEL="${AIPERF_SLURM_SIM_MODEL:-deepseek-ai/DeepSeek-R1-Distill-Llama-8B}"
TOKENIZER="${AIPERF_SLURM_SIM_TOKENIZER:-$MODEL}"
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost
unset HTTP_PROXY http_proxy HTTPS_PROXY https_proxy || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
# Every simulated rank shares this host's local tokenizer path. A local path
# has no Hub repository-readiness frame to broadcast, so bypass that remote
# readiness wait explicitly while leaving normal local tokenizer loading intact.
if [ -d "$TOKENIZER" ]; then
  export AIPERF_RESOLVED_TOKENIZERS='{}'
fi

echo "root=$ROOT work=$WORK"
mkdir -p "$WORK"

# --- mock server -----------------------------------------------------------
MOCK_PID=""
CTRL_PID=""
WORKER_PIDS=()
cleanup() {
  if [ -n "$CTRL_PID" ]; then
    kill "$CTRL_PID" 2>/dev/null || true
  fi
  for PID in "${WORKER_PIDS[@]}"; do
    kill "$PID" 2>/dev/null || true
  done
  if [ -n "$MOCK_PID" ]; then
    kill "$MOCK_PID" 2>/dev/null || true
  fi
  if [ -n "$CTRL_PID" ]; then
    wait "$CTRL_PID" 2>/dev/null || true
  fi
  for PID in "${WORKER_PIDS[@]}"; do
    wait "$PID" 2>/dev/null || true
  done
}
trap cleanup EXIT
if [ -n "${AIPERF_SLURM_SIM_URL:-}" ]; then
  ENDPOINT="$AIPERF_SLURM_SIM_URL"
else
  "$MOCK" --port "$PORT" --host 127.0.0.1 --fast >"$WORK/mock.log" 2>&1 &
  MOCK_PID=$!
  ENDPOINT="http://127.0.0.1:$PORT"
  # wait for readiness
  for _ in $(seq 1 50); do
    curl -s -o /dev/null "$ENDPOINT/v1/models" && break
    sleep 0.2
  done
fi

# --- actual Config v2 and generated allocation launcher --------------------
CONFIG="$WORK/benchmark.yaml"
python3 - "$CONFIG" "$MODEL" "$ENDPOINT" "$TOKENIZER" "$WORK/artifacts" "$REQUESTS" <<'CONFIG_PY'
import json, sys
path, model, endpoint, tokenizer, artifacts, requests = sys.argv[1:]
with open(path, "w") as handle:
    json.dump({"schemaVersion": "2.0", "randomSeed": 42, "benchmark": {
        "model": model, "endpoint": {"url": endpoint, "type": "chat"},
        "tokenizer": {"name": tokenizer},
        "dataset": {"type": "synthetic", "entries": int(requests), "prompts": {"isl": 128, "osl": 8}},
        "phases": {"type": "concurrency", "requests": int(requests), "concurrency": 4},
        "artifacts": {"dir": artifacts},
    }}, handle)
CONFIG_PY
GENERATE=(--config "$CONFIG" --worker-groups "$WORKER_GROUPS" --run-dir "$WORK/run" --output "$WORK/job.sbatch")
if [ -n "$CTRL_PORT" ]; then GENERATE+=(--controller-port "$CTRL_PORT"); fi
"$BIN" slurm generate "${GENERATE[@]}" || { echo "slurm generate failed"; exit 1; }
mkdir -p "$WORK/bin"
install -m 755 "$ROOT/crates/aiperf/scripts/slurm_sim_srun.sh" "$WORK/bin/srun"
ln -s "$BIN" "$WORK/bin/aiperf"
export PATH="$WORK/bin:$PATH"
export AIPERF_SLURM_SIM_WORK="$WORK"
export SLURM_JOB_ID=424242 SLURM_NTASKS="$((WORKER_GROUPS + 1))" SLURM_JOB_NODELIST=127.0.0.1
export AIPERF_SLURM_CONTROLLER_HOST="${AIPERF_SLURM_SIM_CONTROLLER_HOST:-127.0.0.1}"
bash "$WORK/job.sbatch" >"$WORK/launch.log" 2>&1 &
CTRL_PID=$!
wait "$CTRL_PID"; CTRL_RC=$?
echo "allocation launch exit=$CTRL_RC"
echo "===== controller.log (tail) ====="; tail -n 25 "$WORK/controller.log"
echo "===== worker-group-1.log (tail) ====="; tail -n 20 "$WORK/worker-group-1.log"
if [ "$WORKER_GROUPS" -gt 1 ]; then
  echo "===== worker-group-2.log (tail) ====="; tail -n 20 "$WORK/worker-group-2.log"
fi

REPORT="$WORK/artifacts/aiperf-v2.json"
if [ -f "$REPORT" ]; then
  echo "===== REPORT FOUND ====="
  if [ "${AIPERF_SLURM_SIM_INSPECT_REPORT:-1}" = 1 ]; then
    python3 - "$REPORT" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
def find(d, key):
    if isinstance(d, dict):
        if key in d: return d[key]
        for v in d.values():
            f = find(v, key)
            if f is not None: return f
    elif isinstance(d, list):
        for v in d:
            f = find(v, key)
            if f is not None: return f
    return None
for m in ("input_sequence_length", "output_sequence_length", "request_count", "request_latency"):
    print(m, "=>", find(r, m))
PY
  fi
else
  echo "===== NO REPORT at $REPORT ====="
fi
echo "WORKDIR=$WORK"
exit $CTRL_RC
