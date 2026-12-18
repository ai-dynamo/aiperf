---
name: aiperf-verification
description: Select non-vacuous AIPerf proof, capture actual command outcomes, and classify evidence and input-equivalent carries without overstating completion.
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AIPerf Verification

Own the complete claim-to-evidence path. Load only the relevant detail:

| Decision | Contract |
| --- | --- |
| What proves acceptance? | [Proof selection](references/proof.md) |
| How is execution retained? | [Command receipts](references/receipts.md) |
| What does the result establish? | [Evidence and reuse](references/evidence.md) |

Start with a claim/output-surface matrix and its actual consumers. Execute the
smallest sufficient boundary after the owning commit exists. Retain raw results,
real terminal status and applicable selected/passed/ignored/skipped counts.
A successful wrapper, listing, fixture-update pass or zero-test run is not behavior
proof. Source-only work does not justify native builds or model deployment.

Use unique current-run artifacts, complete secret-safe provenance and stable
executing input copies. Inspect startup health and owned liveness on the first
background check; use native completion notifications instead of foreground waiting.
Timeout/transport failure leaves launch effects ambiguous until reconciled.
Hash-verify transferred evidence at both ends instead of trusting a copy's exit 0.
Write evidence exclusive-create at versioned paths so an original is never
overwritten. Size read guards to the artifact class
([custody](references/receipts.md#evidence-custody)).

Classify results as observed, failed, unavailable, interrupted/ambiguous or
reasoned-not-executed. Preserve that label when relaying. Keep original measured
identities on compatible carries: an unrelated main merge does not discard valid
proof, and a clean textual merge does not establish changed integration behavior.

Use [parity](../aiperf-parity-gate/SKILL.md) for Python AIPerf parity claims and the
relevant domain skill for live-system proof. Missing required proof remains missing; external
publication authority cannot turn it into acceptance.
