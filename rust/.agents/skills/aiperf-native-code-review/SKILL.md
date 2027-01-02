---
name: aiperf-native-code-review
description: Review a native Rust AIPerf change against its actual contracts and consumers, validate findings with proportionate evidence, and deliver attributable review without implicit publication.
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Native AIPerf code review

Own the review of a change under `rust/` from target selection through finding
disposition. For Python AIPerf changes use the root `aiperf-code-review` skill. Read
[assessment](references/assessment.md) for independence, claim scope and review
bar; use [collaboration](references/collaboration.md) for immediate handoff and
same-reviewer minor-fix checks. Apply [Graham's rubric](../graham-code-review/SKILL.md)
when reviewing code, without treating style preferences as demonstrated runtime bugs.

## Establish the target

Read actual repository identity, base/head and changed files. Review an immutable
snapshot with enough owning code, callers, tests and specifications to support
claims. Source-only/instruction changes do not need a native binary or mock server.
If the user requested read-only review, do not write reports, execute mutating
cursor operations, edit source or run setup/builds outside that authority.

Verify citations at the revision they describe. Complete negative searches across
relevant file types and name variants; truncated output is not absence. Trace public
authoring normalization and workload registration before blaming a strict wire type
or a shared module. Label source-based hypotheses as reasoned-not-executed.

When reviewing Rust file extraction, verify recursive `#[path]` attachments and
actual module depth on both sides: `pub(super)` refers to the module parent,
not the old file's directory. Recheck imports, visibility and test placement in each supported
`cfg` view. Preserve control-flow ordering during style cleanup and account for
actual rustfmt changes before claiming token or patch equivalence.

## Validate findings

For each finding retain severity, exact location, trigger, concrete consequence,
source evidence, observed execution (or its absence), disposition and limits.
Separate confirmed, partially confirmed, refuted and required-proof gaps. Check
supported platforms/features and credible security boundaries without narrowing
normal product behavior merely because stricter rules are possible.

Use [verification](../aiperf-verification/SKILL.md) to choose proportionate checks.
When runtime behavior genuinely needs reproduction, use a current correctly built
native binary and the owning integration environment; use
[mock-server](../aiperf-mock-server/SKILL.md) only for inference seams it can prove.
Inspect real terminal status, test counts and raw artifacts. A local MLflow SQLite
backend may isolate store-specific noise when that reproduction requires MLflow.

## Deliver and follow up

Keep an attributable report in an ignored working directory, or return full
findings to its writer when read-only. Preserve original reports and append corrections;
never overwrite another reviewer's evidence. Provide every in-scope actionable finding,
including lows/nits, and confirm fixes against affected neighbors — except a
nit-only correction, which is confirmed without a further review round.

Draft GitHub/GitLab comments only when requested. Before posting, obtain the required
publication approval, show the exact content and resolve current diff-side/line anchors
from the actual PR/MR. Do not invent patch positions or claim a post succeeded
without observing it. Source edits, pushes and PR mutations require separate authority.
Report reviewed revision, findings/report path, executed checks and unverified gaps;
include a review URL only if one was actually created.
