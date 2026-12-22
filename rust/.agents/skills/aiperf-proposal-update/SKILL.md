---
name: aiperf-proposal-update
description: Maintain one evidence-backed design-proposal lifecycle state and authorized owner assignment without posting progress comments on the proposal.
license: Apache-2.0
metadata:
  author: NVIDIA
  tags:
    - aiperf
    - design-proposal
    - enhancement-proposal
    - github
    - lifecycle
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: CC-BY-4.0
-->

# Design-proposal lifecycle

The primary proposal body is the specification; lifecycle state is tracking
metadata. Your project's design-proposal process defines where that state lives:
lifecycle labels on a tracked issue, or a status field inside a proposal
document (for example the `**Status**:` line of an
[ai-dynamo/enhancements](https://github.com/ai-dynamo/enhancements) proposal,
changed through a reviewed PR). Use
[aiperf-proposal-create](../aiperf-proposal-create/SKILL.md) for accepted
contract edits. **Never post progress, review or approval comments on the
proposal.** Implementation evidence belongs in run records and the
implementation PR.

Keep exactly one lifecycle state. Map these meanings onto the states the project
actually defines rather than assuming names match:

| Meaning | Actual state |
| --- | --- |
| Draft | Incomplete proposal, or a substantive revision needing review |
| Under review | Owner or reviewer design review, or implementation PR open |
| Approved | Current proposal accepted; implementation not started |
| Implementing | Implementation started; no implementation PR open |
| Done | Implementation merged and acceptance satisfied |
| Deferred, rejected or replaced | Explicit corresponding product decision |

A lightweight marker and area labels or categories are not lifecycle states;
preserve them. A proposal with an open implementation PR stays under review
rather than approved. A substantive revision returns to draft or under review
when fresh review is needed; formatting or code-only changes do not
automatically change lifecycle.

## Read, decide, write, reconcile

1. Resolve the actual venue and proposal, and read the current body, lifecycle
   state, owner, relevant discussion, PR state and accepted evidence. A bounded
   status query does not grant a queue assignment or authority to change
   product state.
2. Establish the requested change and its authority. The owner (sponsor,
   shepherd or person in charge, as the project names it) is the person
   responsible for shepherding review; do not assign a person from area-name
   guesses. Approve, defer, reject and replace decisions require actual
   authorized direction, not a reviewer model's recommendation or an issue
   timestamp.
3. For an authorized transition, replace the current lifecycle state with
   exactly the selected one, preserving unrelated labels, fields and human
   metadata. Use the states and labels that actually exist; the crate layout
   suggests semantic areas, not guaranteed remote label names. If the proposal
   changed meanwhile, reconcile first.
4. Read back the result. After an ambiguous failure, inspect the landed state
   before retrying. Record the observed state and owner, the decision evidence
   and any limitations; do not report a queued edit as a successful transition.

A local-only proposal has no external lifecycle to change. An unavailable API
leaves that external effect pending; it does not make local implementation
fail. A lifecycle state never proves exclusive custody, running-agent activity,
executed tests or completion.
