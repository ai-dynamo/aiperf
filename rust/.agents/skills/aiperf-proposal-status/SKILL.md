---
name: aiperf-proposal-status
description: Read design-proposal status, area, owner and related proposals with bounded searches that are explicitly complete or partial.
license: Apache-2.0
metadata:
  author: NVIDIA
  tags:
    - aiperf
    - design-proposal
    - enhancement-proposal
    - github
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: CC-BY-4.0
-->

# Read design-proposal status

Read-only discovery. Resolve the actual proposal venue (a tracker with lifecycle
labels, or a proposals repository such as
[ai-dynamo/enhancements](https://github.com/ai-dynamo/enhancements) where status
lives in each document and open PRs hold proposals under review) and the
requested proposal or topic. Use
[aiperf-proposal-update](../aiperf-proposal-update/SKILL.md) for lifecycle
meanings rather than duplicating state rules. A question about status does not
authorize label or status edits, comments, assignment or implementation.

For a named proposal, read the current primary body, lifecycle state, owner or
sponsor, and relevant linked PRs and evidence. For lists, query the requested
lifecycle and area values with explicit result limits and pagination. Verify the
label or status vocabulary from the venue itself; the crate layout suggests
search terms, not proof that a remote area label exists. Search titles and
bodies for synonyms and alternative subsystem names to find related proposals.
Do not assume a comma-joined label query has OR semantics: establish the
client's search behavior, or union bounded per-label results deduplicated by ID.

Default to active proposals unless history is requested or needed to explain a
replacement; label closed, rejected and deferred work clearly. Report
lightweight classification independently from lifecycle. An incomplete query is
partial, not an exhaustive inventory or evidence of absence. Auth or transport
errors mean unverified, distinct from a confirmed empty result.

Return a concise table of link, title, observed lifecycle, area, owner and
update time, plus relevant unresolved acceptance or PR state. Multiple or
missing lifecycle states are an inconsistency to report, not to silently repair.
An update timestamp is not liveness; an approved or done state alone does not
prove executed acceptance. Do not adopt or begin newly discovered work without a
user assignment.
