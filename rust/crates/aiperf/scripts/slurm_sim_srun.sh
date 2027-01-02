#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Placement-only srun stand-in. Bootstrap is produced by the real --launch.
set -u
set -o pipefail
if [ "${1:-}" = "--kill-on-bad-exit=1" ]; then shift; fi
PIDS=()
cleanup() {
  for pid in "${PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done
  for pid in "${PIDS[@]}"; do wait "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
for ((rank=1; rank<SLURM_NTASKS; rank++)); do
  env SLURM_PROCID="$rank" SLURM_NODEID="$rank" SLURM_STEP_ID=1 \
    "$@" >"$AIPERF_SLURM_SIM_WORK/worker-group-$rank.log" 2>&1 &
  PIDS+=("$!")
done
env SLURM_PROCID=0 SLURM_NODEID=0 SLURM_STEP_ID=1 \
  "$@" >"$AIPERF_SLURM_SIM_WORK/controller.log" 2>&1 &
controller=$!
PIDS+=("$controller")
printf '%s\n' "$controller" >"$AIPERF_SLURM_SIM_WORK/controller.pid.tmp"
mv "$AIPERF_SLURM_SIM_WORK/controller.pid.tmp" "$AIPERF_SLURM_SIM_WORK/controller.pid"
wait "$controller"; result=$?
if [ "$result" -ne 0 ]; then
  for pid in "${PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done
fi
for pid in "${PIDS[@]}"; do
  if [ "$pid" != "$controller" ]; then
    wait "$pid"; worker_result=$?
    if [ "$result" -eq 0 ] && [ "$worker_result" -ne 0 ]; then result=$worker_result; fi
  fi
done
PIDS=()
exit "$result"
