---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Random Number Generation & Reproducibility
---

# Random Number Generation & Reproducibility

Set `--random-seed` when you need AIPerf to replay its authored random
decisions:

```bash
aiperf profile --random-seed 42 ...
```

AIPerf derives independent named streams from that root seed, so adding or
reordering one component does not shift unrelated streams.

## Reproducible boundary

For the same resolved configuration, input assets, tokenizer, and AIPerf build,
a fixed seed controls:

- generated and sampled dataset content
- sampler order and seeded corpus selection
- arrival intervals for Poisson and Gamma pacing
- ramping and request-cancellation decisions
- deterministic sweep variation and trial seeds

The exact dataset contract can also depend on pinned external inputs such as
dataset revisions, tokenizer files, and recorded traces. Those inputs must
remain identical for a replay comparison.

A seed does not make the surrounding distributed system deterministic.
Network scheduling, task interleaving, endpoint responses, timestamps, worker
assignment, and measured latency or throughput can still vary. Use repeated
trials and statistical comparisons for performance conclusions.

Without `--random-seed`, the root uses operating-system entropy and the
seed-controlled decisions are intentionally non-deterministic.

## RNG backends

The native binary implements two random-number backends. Neither executes
Python.

- `python` (default): Rust implementations of the CPython Mersenne Twister and
  NumPy-compatible PCG64 generators with SHA-256 stream derivation, so seeded
  dataset generation and sampling follow Python AIPerf's streams for the same
  seed and configuration. Request arrival timing is not guaranteed to match a
  Python AIPerf run with the same seed.
- `rust`: BLAKE3 stream derivation with a native PCG64 generator. Seeded outputs
  differ from Python AIPerf.

Select the backend with `AIPERF_RNG_BACKEND`. The match is exact and
case-sensitive; an unrecognized value logs a warning and uses `python`. The
variable must reach the `aiperf` process, so set it on the command or export it:

```bash
AIPERF_RNG_BACKEND=rust aiperf profile ...
# or, for every later command in the shell:
export AIPERF_RNG_BACKEND=rust
```

### Seeded results across builds

Seeded payloads depend on the AIPerf build. For an exact replay, rerun with the
same AIPerf build. When recording a seeded result, record the AIPerf build, the
RNG backend, the sampling strategy, and the tokenizer revision alongside the
seed.

## Comparison checklist

When comparing two seeded runs:

1. Use the same resolved YAML and CLI arguments.
2. Pin dataset revisions, local input files, tokenizer artifacts, and model
   configuration.
3. Use the same AIPerf build and RNG backend.
4. Compare authored inputs or deterministic plan artifacts separately from
   timing metrics.
5. Treat endpoint output and performance measurements as observations, not
   seeded fixtures.
