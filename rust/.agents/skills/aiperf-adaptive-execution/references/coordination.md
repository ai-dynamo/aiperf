<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Agent and resource custody

## Dispatch an outcome

Use independent owners only where their result changes the next action. A brief
contains the outcome/acceptance, absolute worktree and report paths, owned contracts,
current source and reference implementation where one applies, dependencies, authority, evidence and terminal signal. State
lifecycle ownership: context compaction, goal installation and stand-down stay with the
coordinator unless the brief explicitly hands them over (see
[runtime.md, "Goals and custody"](runtime.md#goals-and-custody)). Provision
what it says is provisioned. Choose each owner's model role explicitly through
[model routing](../../aiperf-model-routing/SKILL.md); count descendants and
reviewers in the capacity budget. A role the user has not configured (in their own
agent instructions or the untracked `.agents/model-roles.local.md`) resolves to
the model running the current session, so dispatch never waits on setup. Without
a second model, an independent second opinion is a fresh session that reads the
source itself, recorded as a same-model independent review. Block only when the
user explicitly required a distinct model or family and it is unavailable.

Follow repository restrictions on implementation isolation. An agent already in a
task worktree must not create another implementation worktree without direction.
Resolve shared-file/contract custody before writes. A lane owns its reports; the
coordinator owns integration and the current program view. Read-only reviewers return
attributable findings for an authorized writer rather than violating their boundary.

## Observe actual activity

A spawn registration does not prove a first agent turn. A delivery can update a
last-active timestamp without any agent execution. Confirm a supported completion
route, inspect first-turn/startup health and use harness completion notifications thereafter.
Quiet status is not death: check actual assistant turns, recent commits, report mtimes
and exact owned processes. Do not dump launcher argv; use selected PID/comm metadata.

Distinguish a worker still thinking, finished verdict awaiting delivery, parked owner
after gates, transport interruption and dead agent. Preserve useful context and
resume existing workers when supported. On suspected death inspect owned activity
before archival/replacement; a fixed wait threshold is not a universal guarantee.
Archive completed descendants when no further follow-up is needed, after retaining
reports and handoff state. If the backend makes archived transcripts unavailable,
replacement briefs need the preserved report, not an unreadable session link.

## Shared mutable resources

Each executing proof owns a stable source copy, target compatibility basis and receipt
identity. Whole-tree sync can carry other writers' dirty files and can replace paths
or provenance stamps. Coordinate sync with every active consumer; no unilateral
resync while proof may run. Keep shared caches compatible rather than indiscriminately
cleaning or globally disabling them. Bound cold jobs and storage against actual host
capacity. A clean merge or source hash does not alone prove binary freshness.

Use exact ownership for cleanup. A substring process match can select its watcher or
a foreign job. A failed SSH connection is not a remote negative liveness result;
reconcile uncertain launch effects before a duplicate start. Never edit another
owner's in-flight tooling to repair your launch. Send concrete evidence to its owner.

## Authority and terminal signals

Messages carry findings, changed decisions, blockers, custody and terminal results;
routine progress belongs in state. A child's report is not user approval. Denial and
stand-down boundaries are owned by [the skill](../SKILL.md); preserve them exactly.

A stopped owner may transfer completed proof/publication custody, but cannot waive
missing acceptance or external authority. Retain pending CI/repair ownership even
when productive capacity refills: check required checks once before acting and
never poll CI in a loop. Clean up only owned resources whose retention is
not required, and report what remains.
