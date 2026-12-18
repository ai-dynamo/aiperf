<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Review assessment

Review an immutable committed snapshot or stable proof copy against the requested
user outcome, current owning source/contracts and retained raw evidence. Verify the
actual executable before audit/finding publication. Give reviewers isolated inputs
and report locations; other reviewers' findings/probes are not independent discovery.

Use the requester's review bar and
[graham-code-review](../../graham-code-review/SKILL.md) for code correctness and
repository-appropriate prose. Product review asks what the user can actually do,
what is missing and which acceptance claims remain unproven. Domain proof and
[non-vacuous coverage](../../aiperf-verification/references/proof.md) remain separate obligations.

## Review depth

Review depth and sequence, including how many independent reviews a change needs
and when a final review is required, are owned by
[review gates](../../aiperf-review-gates/SKILL.md).

Treat reachability and absence claims carefully: trace callers to registration,
search naming variants and all relevant file types, inspect totals and workspace
identity, and probe disputed semantics. Truncated search output is not a zero-hit
result. Verify revision-pinned citations at their declared revision.

Follow [collaboration](collaboration.md) for prompt findings,
owner dispositions and same-reviewer checks. Complete all required scheduled gates
before the authorized publication stage. Document unavailable checks explicitly;
publication authority does not turn missing acceptance evidence into a pass.
