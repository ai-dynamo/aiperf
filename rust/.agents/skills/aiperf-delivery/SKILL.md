---
name: aiperf-delivery
description: Deliver an AIPerf feature or defect correction through outcome intake, adaptive execution, verification and independent review.
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AIPerf Delivery

Compose the common contracts rather than duplicating them:
[intake](../aiperf-adaptive-execution/references/intake.md) →
[adaptive execution](../aiperf-adaptive-execution/SKILL.md) →
[proof](../aiperf-verification/references/proof.md) →
[review](../aiperf-native-code-review/references/assessment.md).
When the user's issue tracker (for example Linear or GitHub Issues) is configured,
use the [issue-tracker workflow](../aiperf-issue-tracker-workflow/SKILL.md) for the
authorized issue lifecycle; take no tracker action without a designated issue.
For a defect, use the [diagnosis profile](references/bugfix.md) before selecting
an implementation: reproduce, compare competing causes and add a failing control.

Deliver the user journey, not merely an intermediate API. Identify existing owners
and reusable implementations, required boundary proof and dependencies. Obtain
independent product advice before material scope reduction or proof substitution;
retain the evidence-backed decision. If an AIPerf Enhancement Proposal (AEP)
governs the contract, update its primary proposal and lifecycle through the
[proposal skills](../aiperf-proposal-update/SKILL.md), not progress comments.

Use the [portable role briefs](roles/coordinator.md) and explicit model roles from
[model routing](../aiperf-model-routing/SKILL.md) for useful independent work. Resolve shared contract ownership before
writes. The primary coordinator prepares imminent dependencies while implementers
work; workers do not create nested implementation worktrees by default.

Run state lives in the local scripts by default:
[scripts/create_run.py](scripts/create_run.py) creates a private run directory and
[scripts/read_run_state.py](scripts/read_run_state.py) prints a bounded view of its
`state.md`. They use only the Python standard library and store runs under the
repository-ignored `.agents/runs/` unless `AIPERF_RUN_STATE_ROOT` or `--root` names
another directory you own. Use your own run-state store instead if you have one
([runtime contract](../aiperf-adaptive-execution/references/runtime.md)). Creation
provides private evidence directories, not initialized acceptance or a completed
goal. Current state, logs, reports and message files remain outside Git.

Before closeout distinguish implemented, checked, required live proof, reviewed,
published and merged. Reconcile uncertain external effects before retrying.
Publish only within the task's authority; confirm merge before its issue/AEP Done.
A local-only request finishes locally. Triage retains pending-CI custody separately
from productive refill capacity: check the PR's required checks once before acting
and never poll CI in a loop.
