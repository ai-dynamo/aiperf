<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Fault injection and request evidence

Read current `crates/mock-server/src/config.rs`, `state.rs`, `handlers.rs`,
`request/capture.rs` and `request/recorder.rs`. Select the actual supported engine
and route; fast-path throughput modes do not automatically implement all faults.

## Seeded response errors

`--error-rate` is percentage-based: 45 means 45%, 0.5 means 0.5%, not 50%.
`--error-status-codes` selects the HTTP menu; Retry-After applies to injected
429/503 responses according to --error-retry-after. --random-seed controls the
error stream, but concurrency/arrival order and warmup still affect which request
observes a draw. --error-budget and structured midstream rate/depth are additional
source-defined controls; inspect exact units/interaction before use.

`--error-midstream-rate` is a 0..1 streaming probability distinct from HTTP error
percentage. The chat fixture can emit up to three partial token frames before a
terminal SSE error, without ordinary usage/DONE completion. Native classification
lives in `crates/core/src/transport_http_wire/sse/reader.rs`; inspect pseudo-status/type
and retained partial packets, not just a successful process exit. A pre-stream
HTTP rejection does not prove midstream handling.

Use `crates/aiperf/tests/e2e/test_error_fidelity.rs` as the current worked producer/
consumer proof. Assert raw error status/type/code, selected menu, partial content
and still-required summary artifacts. Distinguish normal successful records,
transport errors and retry effects. An injected-error workload can legitimately
exit successfully, so exit alone cannot establish error accounting correctness.

## Deterministic JSON failures

--fail-request N is one-based per supported route; --fail-when-input-contains
recursively matches string input. Triggers combine with OR. --fail-endpoint chooses
an exact route; --fail-status (400..599) and --fail-body configure the response.
Explicit response/route overrides require a trigger. These fixtures require Axum
and one process. Readiness/warmup calls count, so serialize call-number tests.

The request::capture route predicate is authoritative. Any fault/body-recording
option applies an 8 MiB buffered cap to supported JSON inference POSTs, including
routes not selected by fail-endpoint. Length failures are 413; body read/transfer
failures 400. Multipart, management, gRPC, WebSocket and exporter paths are not
implicitly covered by this deterministic JSON fixture. Responses history is not
persisted by this HTTP mock.

## Recording and sensitive bodies

--record-requests with --record-request-bodies writes the extra .bodies.jsonl
sidecar with endpoint, decoded body and initial HTTP status. It is explicit opt-in,
create-new/collision-refusing and mode 0600 on Unix; never truncate another run's
record. It can contain prompts, tokens, headers or other secrets: define retention
and disclosure before enabling it. Recorder setup forces one worker/process,
requires tokenizer accounting, and rejects no-tokenizer and blocking/uring/
ludicrous-speed engines. Programmatic configs do not automatically open recorders.

Use a distinct owned output path and inspect actual failed/successful body records
and unchanged ISL/OSL output separately. A bounded in-memory capture capacity can
support assertions but is not durable full-corpus capture. Preserve failed attempts
and label missing/truncated observations; never publish raw bodies as routine logs.
