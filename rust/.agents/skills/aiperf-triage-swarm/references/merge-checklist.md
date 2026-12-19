<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Pending PR closeout

A review-ready PR opening refills productive capacity. Retain distinct custody
for CI follow-up, branch repairs and coordinator merge/closeout. Keep the worktree
and evidence recoverable; do not archive the only usable handoff.

## Before an authorized merge

1. Refresh remote main and actual PR head/base, draft state, reviews and checks.
   Integrate incoming main through [commit hygiene](../../aiperf-commit-hygiene/SKILL.md),
   preserving both changes and stable executing inputs. Inspect the cumulative
   diff and shared indexes/contracts.
2. Account for the [required review gates](../../aiperf-review-gates/SKILL.md) at this
   change's blast radius. Carry input-equivalent
   judgments with their original identities; review conflict resolutions and
   affected edits. A pure main merge does not invalidate unaffected conclusions.
3. Establish outcome proof and the granted CI policy with literal run identities.
   Expected jobs must exist and reach the required terminal outcomes. Missing,
   pending, skipped or failed checks are not a green gate. Read the required
   checks once, immediately before acting; never poll CI in a loop.
4. Confirm the published payload is the reviewed candidate or an examined delta.
   Confirm repository, target base and merge method match granted authority.
5. Execute the authorized merge. On an ambiguous response or changed head/base,
   reconcile remote state before retrying; do not assume success or duplicate it.

A CI failure returns to the existing repair owner or one explicitly assigned
replacement. Reconcile overlap with refilled work before concurrent edits.

## After merge or stand-down

Verify the actual landed merge and record its identity. Read current issue state
before an authorized forward transition to Done; retain concise evidence and the
PR link through the [issue-tracker workflow](../../aiperf-issue-tracker-workflow/SKILL.md).

Remove a worktree only within cleanup authority after inspecting dirty/untracked
work and proving it is disposable. Stop owned watches when their responsibility
ends; transfer remaining obligations explicitly. Report merged, pending, failed
and handed-off outcomes separately. Stand-down is not permission to abandon or
delete an in-flight job or another actor's resources.
