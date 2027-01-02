---
name: aiperf-triage-swarm
description: Work an authorized issue queue with independent owners, explicit capacity, blast-radius-scaled review gates and pending-PR custody.
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Triage an issue queue

Use [adaptive execution](../aiperf-adaptive-execution/SKILL.md) for the delivery
loop and the [issue-tracker workflow](../aiperf-issue-tracker-workflow/SKILL.md) for
authorized updates in the user's issue tracker (for example Linear or GitHub Issues),
if configured. This companion owns queue selection, capacity and closeout.

## Establish the program

Record the authorized queue/partition, capacity, current stop condition, review
bar, publication/merge/CI policy and external-write authority. Fetch the queue in
bounded pages; distinguish a complete inventory from an interrupted query.
Inspect existing issues, branches, PRs and neighboring coordinators before
assignment. An issue-tracker read/update/read is not an atomic lock. Reconcile actual
custody before conflicting writes; do not seize foreign work.

Dispatch a checkable [packet](references/lane-packets.md) and apply the
[lane contract](references/lane-contract.md). Use explicit
[model routing](../aiperf-model-routing/SKILL.md). Keep active ownership and pending
signals in the selected run-state backend (by default the
[local run-state scripts](../aiperf-delivery/scripts/create_run.py)); [program-state.md](references/program-state.md)
explains the queue-specific fields.

## Drive useful capacity

Owners execute routine implementation and fix-forward work. The coordinator
prepares likely tooling, cache, environment and source-contract roadblocks within
granted authority; delegates independent research; and arbitrates shared mutable
resources. Do not allocate compute or download models just because preparation
could help. Protect running commands' consumed input trees.

Use [review gates](../aiperf-review-gates/SKILL.md) at each change's blast radius:
three independent initial
reviews ([Graham](../graham-code-review/SKILL.md), source contract, product
alignment), followed by a final review by the user's designated strongest reviewer.
Unconfigured roles resolve to the current session's model; an independent review
then runs in a fresh session and is recorded as same-model independent review. Correct every Low or higher finding, then re-review; a nits-only pass is
approval. Input-equivalent main merges preserve prior review facts.

## Refill without abandoning custody

A review-ready PR opening frees its implementation slot immediately, not its CI,
repair or merge responsibilities. Keep each pending PR's watcher, branch-repair
owner and coordinator closeout owner explicit. Check a PR's required checks once
before acting on it; never poll CI in a loop. External blockers likewise free
productive capacity while preserving a resumption record. Reconcile overlap
before returning a refilled worker to an old branch repair.

Follow [merge-checklist.md](references/merge-checklist.md) within the actual
publication and merge authority. No review substitutes for required CI. Confirm
merge before an authorized issue transition to Done. Stop/refill/drain according to the latest
operator direction; a subordinate goal or scheduler cannot override stand-down.
Report merged, pending, blocked and skipped issues separately, handing off every
remaining responsibility before ending the program.
