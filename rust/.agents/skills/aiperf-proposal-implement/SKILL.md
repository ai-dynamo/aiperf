---
name: aiperf-proposal-implement
description: Deliver an assigned design proposal through current source contracts, explicit acceptance proof and fresh milestone and final Graham review.
license: Apache-2.0
metadata:
  author: NVIDIA
  tags:
    - aiperf
    - design-proposal
    - implementation
    - github
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: CC-BY-4.0
-->

# Implement a design proposal

Implement the proposal the user assigns. Lifecycle state is not an execution
gate: a draft state does not block an explicit implementation request.
Conversely, an approved proposal is not itself assignment, resource or
publication authority. Use [delivery](../aiperf-delivery/SKILL.md) and its
adaptive runtime for execution.

## Establish acceptance

Read the primary proposal (the tracked issue or the proposal document) and
relevant discussion, or the local proposal file the user names. Read scoped
instructions, the workspace manifest and crate layout, and executable producer
and consumer source. Preserve accepted external contracts over
internal Rust layouts. Reconcile material conflicts between the proposal and
current contracts with the user while continuing independent safe work; do not
silently defer or waive a criterion.

Build the acceptance and output-surface matrix through
[verification](../aiperf-verification/SKILL.md). Identify dependency order,
owned crates, public, wire, config and artifact contracts, defaults, error paths
and the hardest proof environment. Inspect existing branches, worktrees, PRs and
neighbors before selecting isolation; reuse the assigned task worktree rather
than nesting one.

## Implement and review milestones

Commit coherent whole-file changes before testing; correct failures in signed
append-only commits under [commit hygiene](../aiperf-commit-hygiene/SKILL.md).
Move files with `git mv`, use structural tools for symbol and path migrations,
update all consumers and remove replaced internal APIs together. Do not add
forwarding modules or public cross-crate re-exports to preserve a prior layout.

Each major handoff-worthy milestone (contract or schema, ownership extraction,
transport or execution, user-visible or artifact boundary, or a phase the
proposal defines) gets a fresh independent
[Graham review](../graham-code-review/SKILL.md), routed as
[aiperf-model-routing](../aiperf-model-routing/SKILL.md) describes; when no
second model is available, a fresh session that reads the source is a
same-model independent review and does not block. Repeat on the final cumulative
diff. Resolve every finding and rerun affected proof; a review pass does not
cover failed, blocked, skipped or unrun required checks. Follow
[code review](../aiperf-native-code-review/SKILL.md) for timely findings and
same-reviewer correction checks. Required environments are task-specific, not
universal proposal defaults.

## Keep records separate

A substantive change to intended behavior, API, architecture or acceptance
belongs in the primary proposal via
[aiperf-proposal-create](../aiperf-proposal-create/SKILL.md), only within
authorized external-write scope. Code-only refactors and implementation progress
do not. Use [aiperf-proposal-update](../aiperf-proposal-update/SKILL.md) for
authorized lifecycle changes; never post progress comments on the proposal. A
local-only proposal has no external lifecycle.

Keep separate attributable rows for requirements, findings and their
dispositions, and actual command outcomes. Each names the candidate and inputs,
command or review, coverage, raw evidence and a status of passed, failed,
blocked, skipped, not run or authorized waiver. Use the run's selected state
authority, not another ledger. Put the sanitized implementation summary and
evidence in an authorized PR or handoff, not the proposal body.

Before handoff, check every criterion and promised artifact against actual
results and current source. Publish only when requested or granted, and report
local delivery, review, CI, publication and merge separately. Never call merged
code fully accepted while required proof remains unavailable.
