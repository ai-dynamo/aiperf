<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Finding collaboration

[Assessment](assessment.md) owns the review bar and snapshot.
This reference owns the finding-to-disposition exchange; do not restart useful reviews
merely to send context again.

Send actionable findings promptly: concrete claim, smallest source location,
observed/source evidence, severity, uncertainty and needed fix/proof/decision.
Distinguish demonstrated bugs, missing required proof, plausible unexecuted concerns
and out-of-scope suggestions. Do not relay an unverified allegation from another review as fact.

The owner checks the actual source, fixes the defect or gives an evidence-backed
rejection. The reviewer checks that disposition and affected neighbors while
continuing independent work. Fix in-scope lows/nits, comments, docstrings and docs
even after a passing verdict; use the owning repository's style.

Resume the same reviewer for deltas that change behavior, contracts or required
proof when available. Material changes receive
proportionate independent reassessment. If the original reviewer is terminal,
disclose substitution and anchor the replacement on the original findings and delta.
Retain unaffected conclusions under [evidence reuse](../../aiperf-verification/references/evidence.md).

Keep reports private to independent reviewers and attributable. Read-only reviewers
return full findings for authorized persistence; writable reviewers receive distinct
absolute destinations. Recover truncated relays before counting a verdict. Preserve
needed evidence before retiring probe worktrees, and verify cleanup rather than
claiming it. A report written without completion delivery still needs custody.
