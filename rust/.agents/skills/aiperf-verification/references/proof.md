<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Acceptance proof

Derive verification from acceptance and real consumers, not the convenient test
filter or the files edited. Read the public decoder/normalizer, runtime path and
artifact consumer; strict wire types alone do not establish authoring behavior.

Create a small proof matrix: **claim → input/boundary → observable assertion →
command/environment → blocking or claim-narrowing**. Include every promised
stream, log, schema and artifact, default configurations and failure paths.
A library test constructing a configuration directly does not prove CLI validation.

Choose the narrowest sufficient route: source/policy checks for instructions,
focused unit/integration tests for behavior, raw-output end-to-end assertions for
user-visible contracts, [mock-server](../../aiperf-mock-server/SKILL.md) or
[parity](../../aiperf-parity-gate/SKILL.md), and Kubernetes only when required.
Required shared fields/traits need constructor/implementation coverage across
all affected targets and supported feature combinations. Check actual Cargo target
and libtest filter semantics; multiple positional filters are not a union.

## Reject vacuous proof

- Retain selected/passed/failed/ignored/skipped/filtered counts and actual exit.
  Zero selected tests, ignored discovery and early-return skips do not prove behavior.
- A listing, lint pass, miniature substitute worker or capability version probe
  proves only its seam. Test the real external adapter and process journey.
- Unset fixture-update controls for validation; a value of `0` may still enable
  presence-based golden rewriting. Preserve test-owned environment variants.
- Give proof machinery known-positive and known-failing controls. Verify expected
  failures are detected; structural validation is not semantic review.
- Criterion smoke success is not measurement. Inspect actual measurement mode.

Commit through [Git hygiene](../../aiperf-commit-hygiene/SKILL.md) before checks,
then classify results through [evidence](evidence.md).
A missing required live environment remains unverified: continue useful work,
seek needed authority and narrow claims only where the acceptance contract permits.
