---
name: aiperf-native-kube-sweep
description: Author and submit native Kubernetes sweeps with truthful concurrency, trial/search limits, credential transport and aggregate evidence.
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Native Kubernetes sweeps

Use [kube run](../aiperf-native-kube-run/SKILL.md) for cluster identity and resource
custody, and [adaptive-search.md](references/adaptive-search.md) before authoring
sweep/search/trial configuration. A sweep submission is an authorized external
workload, not a harmless preview.

The operator reconciles an AIPerfSweep and its native sweep-controller; that
controller creates child AIPerfJobs for variation/trial execution. **Static children
are submitted concurrently**, not universally one at a time. Budget peak demand
for the actual plan/admission policy before launch. Do not infer bounded capacity
from variation count alone or assume Kueue serializes trials.

## Author and validate

Read current CRD/schema, `crates/aiperf/src/canonical_options/kube_leaves.rs` and
`kube.rs` sweep handler plus `kube/roles.rs`. Native `kube sweep` declares its own
flags (trials, cooldown, convergence, search recipe/space, variants and deployment
overrides); read its `--help` rather than assuming `profile`'s flags carry over.
Python AIPerf's total-worker examples do not apply to the native topology.

Define grid/zip/scenario or supported adaptive/sample planning explicitly. Parameter
paths are rooted in benchmark semantics; use the current validator for shorthand,
variable axes and supported planner combinations. Count variations/trials and
identify current caps before a real submit. Preview rendering and offline validation
are not proof of planner expansion, admission or successful execution.

Never vary credential-bearing values/headers/URLs, even indirectly through variable
axes or scenarios. They can enter annotations/status/aggregates. Keep credentials
fixed through supported Secret-backed injected env transport; verify redacted
persistence and actual rehydration without printing the secret.

## Observe and collect

Capture actual sweep/child identity, config/image and effective run lineage.
Observe parent status and concrete child CRs. Only logs supports variation/trial
selectors; results/debug/cancel need their native supported explicit job selectors.
Resolve child names from observed parent state, not a guessed naming convention.

Inspect requested trials, child outcomes, failure/cancel buckets and full aggregate
artifacts. Static Kubernetes sweeps materialize the cluster schedule upfront, so
some multiRun behavior (per-cell convergence early-stop, for example) is inert
there and differs from local orchestration; read the CLI's warnings and do not
advertise inert settings as enforced. Adaptive proof must inspect actual objective trajectory,
feasibility constraints and termination reason, not just a best-point summary.

Large aggregates can be truncated in CR status; retrieve full artifacts through
the results path. Partial downloads fail even if some children arrived. Cancellation
is not guaranteed result harvest. Preserve evidence before authorized cancel/delete,
use `--kind AIPerfSweep` for native cancel where needed, and retain pending child/
result cleanup custody until actual terminal effects are confirmed.
