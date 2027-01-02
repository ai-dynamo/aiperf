#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Interleaved whole-load A/B/null driver for the graph outside-span fix.
#
# Usage:
#   tools/graph_outside_span_ab.sh <format> <rounds> <samples> <outdir> <base_bin> <head_bin>
#
# Each round runs three legs back to back in a fixed rotation:
#   base_a  the BASE binary (the parent commit plus the bench instrumentation)
#   head    the HEAD binary (BASE plus the change under test)
#   base_b  the BASE binary again, a second independent process (the null)
#
# base_a vs base_b is the null: same binary, same corpus, different process.
# base_a vs head is the effect. Interleaving the three legs spreads any drift
# (CPU frequency, page cache, neighbour load) across all of them.
#
# One invocation of the bench binary emits a JSON object with `samples`, each
# carrying `wall_ns`, `load_ns`, `outside_ns` and the facet re-runs. Every
# invocation is appended as one line to <outdir>/<format>.jsonl.
#
# Build both legs with the same compiler and the same `CARGO_TARGET_DIR`
# settings; the receipt only compares them to each other.
#
#   cargo bench -p aiperf-workloads --bench input_graph_outside_span --no-run
#
# `--no-run` prints the executable path; copy it aside as the leg binary.
#
# Analyze the result with:
#   python3 tools/graph_outside_span_ab_analyze.py <outdir> <format>...

set -euo pipefail

# The product recorder captures its mode at construction, so the env var must be
# set before the bench process starts or `load_ns` is null and the outside-span
# share cannot be computed.
export AIPERF_DATASET_TIMING=1

format="${1:?format}"
rounds="${2:?rounds}"
samples="${3:?samples}"
outdir="${4:?outdir}"
base_bin="${5:?base binary}"
head_bin="${6:?head binary}"

mkdir -p "${outdir}" "${outdir}/work-${format}"
out="${outdir}/${format}.jsonl"
: > "${out}"

run_one() {
  local leg="$1" bin="$2"
  local line
  # The bench exits nonzero on a failed measurement, which aborts this script
  # under `set -e` instead of recording a leg that produced no receipt.
  line="$("${bin}" --format "${format}" --samples "${samples}" --workdir "${outdir}/work-${format}")"
  printf '%s\n' "${line}" | python3 -c '
import json, sys
leg = sys.argv[1]
doc = json.loads(sys.stdin.read())
doc["leg"] = leg
print(json.dumps(doc, sort_keys=True))
' "${leg}" >> "${out}"
}

for round in $(seq 1 "${rounds}"); do
  echo "round ${round}/${rounds} format=${format}" >&2
  run_one base_a "${base_bin}"
  run_one head   "${head_bin}"
  run_one base_b "${base_bin}"
done

echo "wrote ${out}" >&2
