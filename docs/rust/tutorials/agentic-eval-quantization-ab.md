<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Agentic Eval Quantization A/B

> **Scope note.** This tutorial uses `aiperf eval run`, `aiperf eval report`
> and `aiperf eval compare`. See the [eval CLI reference](../reference/eval-cli.md)
> for the full flag-level contracts.

This tutorial evaluates the same locked agentic tasks against an original
and a quantized model endpoint, then reports a statistically interpretable
quality difference. A single task's reward is one verifier's answer for one
package, **not** an A/B verdict or an estimate of uncertainty — the verdict
comes from the paired comparison over the task set.

## The workflow

1. **Lock the dataset and prepare it** (once): the same task lock drives
   both arms, so the comparison is paired by construction.
2. **Run both arms** with `aiperf eval run`, one endpoint profile per arm
   (for example `bf16` and `fp8`). Two forms:

   - one run directory whose configuration carries both endpoint profiles
     (the eval run scheduler interleaves the arms), compared as
     `aiperf eval compare runs/q8 --endpoint-profile-a bf16 --endpoint-profile-b fp8`;
   - one run directory per arm, compared as
     `aiperf eval compare runs/bf16 runs/fp8`.

   Endpoint profile ids are user-chosen labels printed in the shareable
   outputs: do not put secrets or hostnames in them.
3. **Read each run's report**: `aiperf eval report runs/q8` writes
   `report.json` and `report.md` into the run directory — the per-profile
   "N passed / M eligible, k excluded, v unscored, u infrastructure-failed,
   h harness-faulted" counts, pass@1 ± SE, pass@k, breakdowns, and the stop
   and turns histograms.
4. **Compare**: `aiperf eval compare` prints the paired difference (arm B
   minus arm A), the verdict, the resolution, the significance test, the
   power table and `repetitions_needed`, and the per-task flips. Task ids
   print as 16-hex keyed hashes (the key lives only in the run directory's Protected
   `plan.json`, so a holder of the run directory can verify a known task
   id's row, but the shareable output never prints raw ids).

## Reading the verdict

The verdict gates on the tolerance d0 (default **0.03** absolute pass rate,
`tolerance_source: default`) against the primary interval, a seeded
wild-cluster bootstrap by repository:

- `within` (exit `0`): the interval lies inside ±d0 — the arms are
  indistinguishable at this tolerance.
- `outside` (exit `3`): the interval lies wholly outside ±d0 — the
  difference exceeds the tolerance.
- `inconclusive` (exit `4`): the evidence cannot resolve d0; the output's
  `repetitions_needed` says how many more repetitions per task would reach
  80% power at the tolerance (or `unreachable` when between-task variance
  dominates — add tasks, not repetitions).

`repetitions_needed` prints for every compared run (it is the gap to 80%
power at d0, so it is 0 or small when a `within` verdict is already
well-powered, and large when the run was underpowered even though the
interval happened to land inside ±d0). In text output the line is omitted
only when no tasks were compared at all; in `--format json` the field is
always present and is `null` whenever there is no estimate (fewer than two
tasks compared, or the estimate is unreachable).

A release pipeline can gate on the exit code: `aiperf eval compare
runs/bf16 runs/fp8; echo $?` is `0` only when the quantized endpoint is
within tolerance **on real paired evidence** — a run where nothing
measurable executed (a total outage, a harness fault, or every trial
excluded in both arms) verdicts `inconclusive` with the shared failure kind
named and exits `4`, never `0`. `--tolerance 0.01` evaluates one comparison against a
tighter bound and records `tolerance_source: cli` beside the printed d0.
Two runs compare only when their comparability keys match (the lock,
selection, agent definition, limits, sampling, verification and fidelity
labels, and the aiperf version); a mismatch refuses with the differing field
named, and `--allow-diff <field>` waives a known difference.

## Interpreting the numbers honestly

- Scores are **relative A/B evidence** under the `aiperf-shell-v1` prompt, not
  leaderboard-comparable results.
- Verification is fresh (`fresh_verify`: a new container plus
  `git apply --index`) on as-published task images. Image policy matches Harbor, but fresh
  verification and the native prompt do not establish whole-harness parity.
- The comparison lists tasks excluded or unscored in only one arm; above a
  declared share the verdict is forced `inconclusive`, because the arms no
  longer measure the same tasks.
- Small comparisons are honestly weak: a handful of tasks or repositories
  cannot resolve a 3-point tolerance, so the verdict there is usually
  `inconclusive` — and a degenerate resampling shape (for example two
  equal-size repositories whose flips cancel) yields **no interval at all**
  rather than a zero-width one, because a zero-width interval on varying
  data would claim certainty the evidence does not support; the degeneracy
  test is robust to floating-point rounding, so shapes whose cluster sums
  cancel only in exact arithmetic are caught as well. Even with that
  guard, cluster-robust intervals are asymptotic, so with few repositories
  the false-`outside` rate can be well above the nominal level. Treat any small-sample
  `outside` as a prompt for more tasks, not a gate.
- Training-data contamination of the model under test is not ruled out by
  this tooling.

## Related

- [Eval CLI reference](../reference/eval-cli.md) — flag-level contracts for
  `eval run`, `eval report` and `eval compare`.
- [Agentic Evaluations](../accuracy/agentic-evals.md) — the single-task
  guide.
- [Agentic Trace Replay](agentic-trace-replay.md) — replaying finished
  trajectories as load.
