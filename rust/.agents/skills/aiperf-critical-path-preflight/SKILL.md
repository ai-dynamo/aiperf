---
name: aiperf-critical-path-preflight
description: Use when an AIPerf task has slow Rust build, test, end-to-end, mock-server, image, or Kubernetes work that can be prepared before the main change is ready.
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AIPerf Critical-Path Preflight

Move useful stable preparation off the critical path without starting dependent
proof prematurely. Inspect existing jobs, caches, servers and authority first.
For remote hosts, schedulers and connected tools read
[remote tooling](references/remote-tooling.md).

Record purpose, owner, actual target/cwd, consumed inputs, prerequisites, cache/
artifact identity, environment mismatches, absolute log path and completion condition.
Provision directories and dependencies before a brief calls them provisioned.
Preserve the complete relevant environment; abbreviated prefixes can create false
cache misses or inflate targets. Do not install the project merely to run a source-only
checker: inspect hooks and uv/Maturin setup paths before they can compile.

Reuse compatible dependencies and configured compiler caches. Distinguish warm
registry artifacts from source-root/profile-sensitive workspace products. Baseline,
bisect and candidate controls must not share stale outputs; isolate incompatible
inputs and establish actual rebuild freshness. Do not clean shared caches or touch
all sources ritualistically. Cache-copy timeout is not completed preparation.

For required live proof verify the actual interpreter and locked dependencies,
image/mount view, hardware/runtime/fabric, storage, namespace and credentials.
A warm Hugging Face cache does not necessarily avoid metadata calls; use a verified local
snapshot where required. Record the discrepancy rather than silently changing venue.

Bound cold-compile concurrency and temporary storage against actual capacity.
Inspect owned processes, not raw load alone. Strict measurement windows need a
machine-checked quiet entry condition; asynchronous "hold" messages to other
agents are not an exclusion mechanism on their own. A hold overrides standing
launch clearance.

Keep executing proof copies and synchronization metadata stable. Queue sync until
consumers drain; whole-tree transfers may carry other writers' uncommitted changes. Use expected
identity guards where supported. Reuse results through
[evidence](../aiperf-verification/references/evidence.md), not new-SHA restarts.
Updated mock source is a dependency of its rebuilt server; unrelated edits need not
invalidate a healthy compatible server. Never stop or release jobs and resources
you do not own.
