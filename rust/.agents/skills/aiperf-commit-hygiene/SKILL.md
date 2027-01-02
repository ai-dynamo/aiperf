---
name: aiperf-commit-hygiene
description: Use when committing AIPerf changes or integrating upstream into an owned branch.
license: Apache-2.0
metadata:
  author: NVIDIA
  tags: [aiperf, git, commits]
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AIPerf Commit Hygiene

Commit coherent whole-file changes **before** builds/tests. Fix failures in new
signed-off commits. On shared or reviewed branches keep history append-only: do
not stash, amend, rebase or reset, and do not generalize a one-off exception.

## Checkpoint without taking foreign work

1. Verify the assigned absolute worktree/branch, full status, index and ownership.
   A clean worktree can still contain overlapping committed changes.
2. Format owned files and inspect every changed hunk. Move files with `git mv`,
   then edit; do not reconstruct moved files. Keep ignored evidence outside Git.
3. Stage explicit complete paths, not `git add -A`, `git add .` or hunks.
4. Inspect the **whole index**: explicit `git add` does not protect a bare commit
   from already-staged riders. In shared trees use an explicitly scoped commit
   and, when hooks need isolation, a separately initialized temporary index under
   coordinated custody. Never erase foreign staged/working content.
5. Write the message to a file outside the repository and use
   `git commit -s -F FILE` with owned paths where needed. Preserve configured signing and hooks; signing
   and DCO signoff are different. Do not pipe commit output or bypass hooks.
6. Check real exit, resulting SHA and `git show --stat` before calling it committed.
   On hook failure retain the message, reconcile only owned staged state, fix,
   restage whole files and retry the uncreated commit. Do not release ambiguous
   shared-index custody to the next writer.

Inspect source-only hook setup: a nominal Python/lint command can trigger an
editable native build. Run explicit build/test proof after the commit exists.
A WIP checkpoint is recovery, not acceptance. If committed content exposes secrets,
stop publication and obtain remediation direction without rewriting history yourself.

## Integrate and publish only within authority

Fetch and merge advancing `origin/main` into the owned branch at intake/resume,
meaningful boundaries and before gates/publication. Protect executing proof copies.
Resolve conflicts as the intended union; whole-file ours/theirs can silently lose
cleanly auto-merged rows. Verify ancestry, expected integrated tree, reviewed
content delta and new consumers. A patch-id mismatch alone can be context drift.

[Evidence](../aiperf-verification/references/evidence.md) owns input-equivalent reuse; a new
SHA does not mandate blanket re-review. Recheck resolutions and affected consumers.
Before an authorized push/PR, reconcile the current remote state and derive the
repository/base from actual identity. Watch the intended workflow, literal head
and required jobs, not a momentarily green check set. Reruns can retain stale merge
refs. Preserve worktrees on failure; cleanup requires verified ownership and no
unpublished/dirty work. No implicit push, merge, release or destructive cleanup.
