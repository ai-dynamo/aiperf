<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Evidence and reuse

Classify what was actually established, independently of what was intended:
**observed pass/failure, unavailable, interrupted/ambiguous, reasoned-not-executed**.
Preserve these labels when relaying findings. A source-based dead-code claim is a
hypothesis until demonstrated or explicitly labeled as reasoning.

Use [receipts](receipts.md) for capture. Derive revision,
argv, features, environment, executable/image identity and timings mechanically
where the claim needs them. A requested configuration, supplied SHA or copy label
is not observed runtime provenance. A record of a file sync proves what was copied,
not that sources remained unchanged throughout execution.

## Reuse without rebinding

Classify a carried result as measured on the candidate, equivalent-input carry,
or stale/recheck required. Preserve its original measured revision and state the
comparison basis: consumed source, generated inputs, dependencies, features,
toolchain and environment as applicable. Source-policy checks consume source;
test/doc changes are not irrelevant merely because production bytes match.

An unrelated main merge does not erase review/test facts. Conversely, a clean
textual merge does not prove new callers or integration behavior work. Recheck
affected claims, not every earlier command; never silently relabel earlier proof.

**The default carry is cheap.** When a merge is unrelated to the claim — it does
not touch the consumed source, generated inputs, dependencies, features, toolchain
or environment — carry the result with its original identity and move on. Do not
re-derive, re-copy or re-run it. Escalate to a recheck only when a
boundary the claim depends on actually moved; record which one, briefly.

A tree-identity check is a **boundary check, not a launch precondition**. Use it
where immutability actually matters — a measurement window, a published artifact,
a differential comparison — not on every build or test. A moved HEAD alone is not
a reason to copy the tree again.

## Keep conclusions bounded

Count executed iterations, not requested loop bounds. A filtered test is not a
suite; a solo failure does not prove load independence or baseline failure.
Attribute all failures and controls precisely. Distinguish environment failure
from product failure using appropriate baseline evidence.

Use unique current-run artifacts and exclude prior-run archives from readers.
Preserve failed evidence, append corrections rather than overwriting history,
and retain root-cause records through closeout. Build summaries and publication
claims from corrected raw evidence, not memory. Stop and redact secret-bearing
material before retaining or sharing it.
