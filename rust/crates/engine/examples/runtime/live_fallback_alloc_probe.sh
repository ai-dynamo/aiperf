#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Drive the allocation/CPU counter correlation run.
#
# One sample is one process: the slice budget is process-wide
# (`AIPERF_BODY_MAX_SLICES`, read once), so the two sides never share a process
# and cannot observe a mixed budget. Side `a` pins the finite 63-slice budget
# (contiguous producer fallback); side `b` runs the raised budget (1024, retained
# views). Neither side relies on the unset default, which is now unbounded.
# Samples alternate a/b/a/b strictly, serially, at identical fragments and an
# identical receiver/drain schedule.
#
# Evidence per run: one CSV line per measured sample (raw, unaggregated), one
# CSV per warmup under warmup/ (retained and excluded from the measured
# aggregates), and a provenance file naming the harness binary, commit, rustc
# and cargo versions, host, load, budgets, schedule and the exact sample
# accounting, plus the summarizer's markdown. This is correlation evidence for
# byte-identical bodies, NOT a benchmark: no latency or throughput is claimed.
#
# Usage: live_fallback_alloc_probe.sh <harness-binary> <out-dir>

set -euo pipefail

BIN=${1:?usage: live_fallback_alloc_probe.sh <harness-binary> <out-dir>}
OUT_DIR=${2:?usage: live_fallback_alloc_probe.sh <harness-binary> <out-dir>}

FRAGMENTS=${FRAGMENTS:-"64 128"}
PAIRS=${PAIRS:-30}
WARMUP=${WARMUP:-5}
MESSAGE_BYTES=${MESSAGE_BYTES:-65536}
READ_CHUNK=${READ_CHUNK:-16384}
READ_DELAY_US=${READ_DELAY_US:-2000}
BASE_COMMIT=${BASE_COMMIT:-0a590561e02de7456ce4cf1d8537c6e2094ea27a}
SIDE_A_BUDGET=63
SIDE_B_BUDGET=1024
# "fragments=sha256" pairs: every sample asserts its oracle digest equals the
# reference run's for the same declared inputs.
EXPECT_ORACLE_SHAS=${EXPECT_ORACLE_SHAS:-}

oracle_sha_for() {
  local fragments=$1 entry
  for entry in ${EXPECT_ORACLE_SHAS//,/ }; do
    if [ "${entry%%=*}" = "$fragments" ]; then
      printf '%s' "${entry#*=}"
      return 0
    fi
  done
  echo "no expected oracle sha declared for fragments=$fragments (set EXPECT_ORACLE_SHAS)" >&2
  return 1
}

if [ ! -x "$BIN" ]; then
  echo "harness binary is not executable: $BIN" >&2
  exit 2
fi
if [ -e "$OUT_DIR" ]; then
  echo "refusing to reuse existing output directory: $OUT_DIR" >&2
  exit 2
fi
mkdir -p "$OUT_DIR"

SIZES_COUNT=0
for _ in $FRAGMENTS; do SIZES_COUNT=$((SIZES_COUNT + 1)); done
SAMPLES_EXPECTED=$((SIZES_COUNT * PAIRS * 2))
WARMUPS_EXPECTED=$((SIZES_COUNT * WARMUP * 2))

{
  echo "timestamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "uname=$(uname -srm)"
  echo "nproc=$(nproc)"
  echo "loadavg_start=$(cat /proc/loadavg)"
  echo "harness_binary_sha256=$(sha256sum "$BIN" | cut -d' ' -f1)"
  echo "harness_binary_path=$BIN"
  echo "base_commit=$BASE_COMMIT"
  echo "harness_head=${HARNESS_HEAD:-unknown}"
  echo "cargo_home=$(printenv CARGO_HOME || echo unavailable)"
  echo "cargo_target_dir=$(printenv CARGO_TARGET_DIR || echo unavailable)"
  echo "rustc_version=$(rustc -V 2>/dev/null || echo unavailable)"
  echo "cargo_version=$(cargo -V 2>/dev/null || echo unavailable)"
  echo "pairs_per_size=$PAIRS"
  echo "sizes=$SIZES_COUNT"
  echo "distinct_size_pair_pairs=$((SIZES_COUNT * PAIRS))"
  echo "warmup=$WARMUP"
  echo "fragments=${FRAGMENTS// /,}"
  echo "message_bytes=$MESSAGE_BYTES"
  echo "read_chunk=$READ_CHUNK"
  echo "read_delay_us=$READ_DELAY_US"
  echo "side_a_budget=$SIDE_A_BUDGET"
  echo "side_b_budget=$SIDE_B_BUDGET"
  echo "samples_expected=$SAMPLES_EXPECTED"
  echo "warmups_expected=$WARMUPS_EXPECTED"
  echo "warmup_executed=$WARMUPS_EXPECTED"
  echo "warmup_retained=$WARMUPS_EXPECTED"
  echo "expect_oracle_shas=$EXPECT_ORACLE_SHAS"
  echo "executions_total=$((SAMPLES_EXPECTED + WARMUPS_EXPECTED))"
  echo "accounting=$SIZES_COUNT sizes x $PAIRS pairs PER SIZE x 2 sides = $SAMPLES_EXPECTED measured samples; $SIZES_COUNT sizes x $WARMUP warmups x 2 sides = $WARMUPS_EXPECTED warmups (warmup/, excluded from samples.csv); $((SAMPLES_EXPECTED + WARMUPS_EXPECTED)) executions total"
  echo "side_a=AIPERF_BODY_MAX_SLICES=$SIDE_A_BUDGET -> contiguous producer fallback"
  echo "side_b=AIPERF_BODY_MAX_SLICES=$SIDE_B_BUDGET -> retained views"
  echo "counted_region=production factory: production body construction + into_wire_body only"
  echo "uncounted=message value, independent oracle (verification), argument parsing, runtime, connect, send"
  echo "cpu_clock=CLOCK_THREAD_CPUTIME_ID (calling thread only)"
  echo "claim=allocation and thread-CPU counters for byte-identical bodies; no latency/throughput claim"
} >"$OUT_DIR/provenance.txt"

sample() {
  local side=$1 fragments=$2 pair=$3 budget=$4 expect=$5 dest=$6
  # Always set the budget explicitly. The unset default is unbounded, so a side
  # that relies on it does not produce the contiguous fallback it declares.
  env "AIPERF_BODY_MAX_SLICES=$budget" "$BIN" \
    --side "$side" --fragments "$fragments" --message-bytes "$MESSAGE_BYTES" \
    --pair "$pair" --out "$dest" --read-chunk "$READ_CHUNK" \
    --read-delay-us "$READ_DELAY_US" --expect-budget "$expect" \
    --expect-oracle-sha "$(oracle_sha_for "$fragments")" >/dev/null
}

mkdir -p "$OUT_DIR/warmup"
# Each warmup gets its own pair index so every warmup CSV is retained; they live
# in warmup/ and never enter samples.csv or the measured aggregates.
for fragments in $FRAGMENTS; do
  for warmup_index in $(seq 1 "$WARMUP"); do
    sample a "$fragments" "$warmup_index" "$SIDE_A_BUDGET" "$SIDE_A_BUDGET" "$OUT_DIR/warmup"
    sample b "$fragments" "$warmup_index" "$SIDE_B_BUDGET" "$SIDE_B_BUDGET" "$OUT_DIR/warmup"
  done
done

for pair in $(seq 1 "$PAIRS"); do
  for fragments in $FRAGMENTS; do
    sample a "$fragments" "$pair" "$SIDE_A_BUDGET" "$SIDE_A_BUDGET" "$OUT_DIR"
    sample b "$fragments" "$pair" "$SIDE_B_BUDGET" "$SIDE_B_BUDGET" "$OUT_DIR"
  done
done

{
  echo "loadavg_end=$(cat /proc/loadavg)"
} >>"$OUT_DIR/provenance.txt"

{
  echo "pair,side,fragments,body_bytes,representation,wire_variant,factory_alloc_events,factory_alloc_bytes,factory_cpu_ns,recv_sha256,recv_len,status,max_slices,oracle_sha256"
  cat "$OUT_DIR"/pair-*-f*.csv
} >"$OUT_DIR/samples.csv"

echo "collected $(($(wc -l <"$OUT_DIR/samples.csv") - 1)) samples into $OUT_DIR/samples.csv"

# The completion marker is written LAST and carries the counts it completed
# with. Its absence means the run is incomplete, whatever files happen to be
# on disk.
{
  echo "complete_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "measured=$(($(wc -l <"$OUT_DIR/samples.csv") - 1))"
  echo "expected=$SAMPLES_EXPECTED"
  echo "warmups=$(find "$OUT_DIR/warmup" -name '*.csv' | wc -l)"
  echo "warmups_expected=$WARMUPS_EXPECTED"
  echo "pairs_per_size=$PAIRS"
  echo "sizes=$SIZES_COUNT"
  echo "distinct_size_pairs=$((SIZES_COUNT * PAIRS))"
  echo "loadavg_end=$(cat /proc/loadavg)"
} >"$OUT_DIR/COMPLETE"
