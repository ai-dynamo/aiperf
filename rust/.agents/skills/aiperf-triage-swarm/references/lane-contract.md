<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Lane custody

One owner is accountable for an issue's implementation, branch/worktree, proof and
reviewer follow-up. The coordinator owns assignment, shared-resource arbitration,
capacity and authorized merge/closeout. Execution follows
[delivery](../../aiperf-delivery/SKILL.md); do not install a parallel lifecycle.

## Accept or recover custody

Read the worker run and inherited decisions, issue/comments, existing PR and actual
worktree state. Confirm the assignment and current authority. Inspect active jobs
and prior effects before retrying an uncertain operation. Preserve the original
intake and evidence when replacing a worker; transfer ownership explicitly.

Reuse owned branches/worktrees after reconciliation. New work starts from fetched
`origin/main` in the assigned isolation. Check neighboring ownership before
expanding into a necessary surface. Shared types, lockfiles and indexes need an
integrator when writes actually collide; never discard a neighbor's changes.

## Deliver proof and review

Read current owning source/specifications and any designated reference
implementation (Python AIPerf) at its pinned revision.
Commit complete coherent files before tests; fix forward. Choose consumer-driven
proof under [verification](../../aiperf-verification/SKILL.md), including defaults
and every promised artifact. Keep actual selected counts, raw results and limits.
Use [review gates](../../aiperf-review-gates/SKILL.md), returning corrections to their reviewers.

Do not reduce the outcome, substitute weaker proof, expand external effects or
change the CI policy on a worker's own authority. Bring the consequential decision
and source-backed alternatives to the coordinator; useful independent work can
continue within existing authority.

## Return and retain

Publish only when the program grants it and gates pass. Signal the actual opened
PR promptly, with candidate, proof/review dispositions and pending obligations.
Apply authorized issue updates through the
[issue-tracker workflow](../../aiperf-issue-tracker-workflow/SKILL.md). Keep the branch/worktree
and reviewer context resumable while CI is pending. A free implementation slot
does not mean this responsibility disappeared.

Custody is a branch, not a directory. Create it before the first commit and push
it before reporting: a worktree checked out at a commit starts on a detached
HEAD, so a sha alone is unreachable by any ref and cannot be reviewed or merged.
Report the branch name with the pushed sha.

When blocked or standing down, return the exact blocker, active resources/jobs,
last verified state, uncertain effects and next safe action. Read-only workers
return messages rather than bypassing report-write restrictions. The coordinator
retains attribution and confirms replacement or closeout custody.
