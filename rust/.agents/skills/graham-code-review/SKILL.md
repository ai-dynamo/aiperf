---
name: graham-code-review
description: >-
  Apply exacting Rust and systems review to changed AIPerf code: ownership,
  errors, tracing, async behavior, performance and minimal scope.
license: Apache-2.0
metadata:
  author: NVIDIA
  tags:
    - aiperf
    - rust
    - code-review
    - standards
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: CC-BY-4.0
-->

# Graham systems review

Use [code review](../aiperf-native-code-review/SKILL.md) for candidate identity,
finding exchange and follow-up. This is a quality rubric, not a mandate to build
or deploy every change. Review changed behavior and necessary consumers, not an
unbounded cleanup. Be direct, concise and source-grounded, never hostile.

## Ground the architecture

Read root and applicable scoped instructions, manifests and owning source.
The public command is the native `aiperf` binary. Trace the actual
producer/consumer boundary and crate owner. Do not add cross-crate re-export
facades or compatibility shims for internal Rust APIs. Keep product/external
compatibility distinct from internal API preservation. The no-cross-package-reexports gate lives at
`crates/engine/tests/runtime/integration/cross_package_reexports.rs`.

For measurement/scheduling hot paths be strict about the injected clock,
worker-local state, streaming framing and absent/finite measurement fields.
Mock-server code is outside the measurement path, but correctness, safety and its
accepted test/benchmark behavior can still block; it is not automatically advisory.

## Inspect each changed path

- **Errors and authority:** Avoid production unwrap/expect unless a proven local
  invariant is documented. Use explicit library errors and useful Display;
  application boundaries can use anyhow. Preserve error context without exposing
  secrets. Bound hostile input before decode, validate before resource promotion,
  reject unknown/ambiguous authority and retain no-follow path protections.
- **Ownership and allocation:** Prefer references/moves and cheap existing handles
  over unnecessary clones, nested pointers or wrapper types. Do not prescribe
  Copy for ownership-bearing values. Place contracts at their semantic owner and
  question redundant abstractions, upward dependencies and scope creep.
- **Concurrency:** Do not reflexively add Arc/Mutex or spawning. Inspect real thread
  topology, cancellation, child/task errors, shutdown, backpressure and RAII cleanup.
  Never hold locks across await. Blocking work must not starve async executors.
  Bounded channels need a justified capacity; unbounded channels need a concrete
  memory/flow-control argument, not happy-path intuition.
- **Timing/performance:** Preserve injected-clock semantics; do not substitute
  wall-clock/Tokio sleep in clock-aware code. Question hot-path allocation,
  synchronization and diagnostics. Performance claims need controlled measurements;
  library/lock choice is not justified by an unsupported “always faster” rule.
- **Tracing:** Use tracing, not log or a misleading tracing-as-log alias. Prefer
  structured fields (`error = %error`, debug values with `?`) over string assembly.
  Info is useful user-facing signal, debug routine internals, trace/omission for
  hot paths. Review redaction and formatting cost as well as log level.
- **Names and comments:** Names promise only implemented behavior. Use clear
  ownership-specific nouns/verbs and meaningful booleans, matching local idiom.
  Remove restatements/history and unused underscore prefixes. Preserve required
  module/public docs; write constraints and interactions rather than ceremony.
  Do not demand unrelated file-layout renames or interface/error-message churn.

## Tests and final pass

Inspect behavioral claims, boundary/default/error/cancellation cases and raw
artifacts. Require focused negative controls where the boundary warrants them.
No arbitrary three-test ceiling: reduce redundant cases, not distinct risks.
Fixtures captured from Python AIPerf or another independent reference, and
independent controls, beat self-confirming goldens.
Unit coverage does not replace CLI/transport/distributed/artifact proof.

Make a final focused pass over changed hunks and affected neighbors for each
rubric above. Report all actionable findings, including low/nit items, with
file:line, concrete rationale and correction/proof. Calibrate severity to impact;
style advice is not automatically a correctness blocker. Separate source-only
reasoning from executed verification. A clean review is valid—never manufacture
findings to satisfy a quota.
