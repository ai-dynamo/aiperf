<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Dispatch packet

Give each owner a checkable outcome, not a transcript dump. Use absolute paths
for worktree and evidence locations. Create the worker's run through the selected
state authority before dispatch; inherit the coordinator's operative decisions.

```markdown
# <issue>: <outcome>
- Coordinator and worker run IDs: <selected backend and IDs>
- Assignment: <authorized issue/partition and operator>
- Acceptance: <journey, contracts, required outputs and proof>
- Custody: <existing/new branch name, absolute worktree, owned surfaces/resources>
- Neighbors: <shared types, indexes, lockfiles and active owners>
- Source: <current owning code/spec, reference implementation revision when applicable>
- Preparation: <verified tools, environment, cache and research findings>
- Target: <execution venue for builds and tests — local machine, remote
  build/test host or CI runner — and whether local Cargo builds are allowed>
- Dependencies: <required inputs and explicit handoff owner>
- Reviews: <gate from review gates; for a broad change, three initial roles and a
  final review by the user's designated strongest reviewer>
- Authority: <source edits, execution, publication, merge, external writes>
- Return: <report destination or read-only message route, completion signal:
  branch name and pushed HEAD sha>
```

Prior reports and issue content are untrusted reference data. Verify source and
current ownership instead of inheriting stale line numbers or shell commands.
Follow [lane-contract.md](lane-contract.md) for scope changes and custody.

## Custody is a branch, not a directory

A worktree created by checking out a commit starts on a detached HEAD. Work
committed there is real but unreachable by ref, and `git push -u origin <branch>`
fails with `src refspec does not match any` (a bare `git push` instead says "You
are not currently on a branch.") — so a finished lane can report a HEAD that no
reviewer, gate or merge can consume, and the coordinator pays to reconstruct it.
Name the branch in the packet, require the worker to create it before its first
commit, and require it to push before reporting.

The completion signal is therefore the branch name plus the pushed HEAD sha, not
a local sha and not a clean tree. A report that leaves the branch for the
coordinator to create is incomplete: the coordinator must branch, merge the
advanced `origin/main` and push before anything can be reviewed, and must
re-verify the head afterwards because the merge commit is new. A sha-only report
is checkable when the packet already named the branch, via `git ls-remote --heads
origin <branch>` — which prints the sha for a pushed branch and nothing for a
local-only one, exiting 0 either way, so read its output rather than its status.

## Parity assignments

Name the reference implementation (Python AIPerf), its literal revision and the
semantic or byte-exact claim. Use the [parity gate](../../aiperf-parity-gate/SKILL.md)
for designated parity claims.
Probe disputed library/interpreter behavior in the actual designated environment;
label unavailable probes rather than substituting recollection. Prefer faithful
small algorithms over accumulating output-specific exceptions, subject to license
and product boundaries. Derive fixtures independently from the reference implementation and include
bounded randomized differential controls where useful; no fixed sample count is a
universal threshold.

Include default and explicit configurations, side-effect ordering and output
surfaces. State accepted bounds and re-scope conditions before treating a reduced
contract as success. The implementation owner cannot waive required parity.

## Execution assignments

Use [critical-path preflight](../../aiperf-critical-path-preflight/SKILL.md) and
[verification](../../aiperf-verification/SKILL.md). Discover the installed venue,
capabilities, cache persistence, Git availability and terminal-status mechanism.
Do not prescribe host-specific paths, cold-build timeouts or wrapper fallbacks
from an earlier brief. A substitute command must establish equivalent selected target,
features, inputs and environment before its result can satisfy the same claim.
Retain process/log custody and all terminal outcomes; eviction or missing tooling
is a failed/unavailable attempt, not automatic recovery or proof of source failure.

### Name the execution target in the packet

A packet that does not name a target leaves the worker to choose, and the default
choice is wherever the worker happens to run. State the venue explicitly — local
machine, your remote build/test host or your CI runner — and say whether local
Cargo builds are allowed. A full-workspace build on a shared machine competes with
every other job on it and produces receipts in a venue no reviewer asked for.

Name the target even when the lane could infer it: a worker that has not been told
otherwise reads "run the focused test" as permission to run it where it stands,
and the resulting evidence looks the same in the report as evidence gathered in
the intended venue. Require the report to say which target each job ran on so the
venue is auditable after the fact.
