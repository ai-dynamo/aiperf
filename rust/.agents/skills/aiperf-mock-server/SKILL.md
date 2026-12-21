---
name: aiperf-mock-server
description: Build and use the standalone Rust mock for native inference, transport, timing, faults, usage, tools, accuracy, telemetry and replay fixtures.
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Rust mock inference server

The standalone `aiperf-mock-server` crate is `crates/mock-server`. Actual owners
are `src/main.rs`, `config.rs`, `app.rs` and handlers under that crate. Read
matching-version help/config for the complete current option set; this guide is
not an exhaustive flag catalog. Most flags have MOCK_SERVER_* env counterparts,
but chat-response-header and chat-bash-script-command do not.

Use [commit hygiene](../aiperf-commit-hygiene/SKILL.md) before any build and
[verification](../aiperf-verification/SKILL.md) for launched-process and result
claims. Reuse an existing compatible owned binary/server where appropriate;
source-only tasks do not need a mock build. New builds can use
`cargo build --locked --release -p aiperf-mock-server` after committing, with the
configured target/cache. Do not assume the binary is under ./target when a wrapper
sets another target directory.

## Launch with explicit purpose and custody

For an offline plumbing target use the actual binary with `--fast --no-tokenizer`
on an owned free port. Fast zeros latency and disables scheduler/prefix cache;
no-tokenizer skips the local Shakespeare corpus, not a default network download.
It produces prompt-cycled rather than varied corpus text. Neither flag proves a
realistic latency/accuracy/performance workload was exercised.

Default bind is 127.0.0.1:8000. Prefer the explicit IPv4 address when using that
bind; localhost can resolve IPv6. Binding non-loopback broadens exposure and needs
scope justification. Verify loopback bypasses ambient proxies. A free-port guess
or SO_REUSEPORT does not prove traffic reaches this instance; establish PID,
command/binary identity, startup log and health/model response before benchmarking.
The first background check proves startup health and process liveness. Use a
bounded watch, not an infinite health retry after a bad flag. Stop only the owned
instance and account for its children/ports.

Point native `aiperf profile` at the actual endpoint and matching type/transport.
Choose deterministic small counts, fixed ISL/OSL/jitter and raw artifact assertions
for smoke proof. Runtime tests can honor AIPERF_MOCK_RS_BIN;
`crates/aiperf/tests/integration/e2e_mock.rs` uses the mock sibling of its selected aiperf binary and can build it when missing. Verify
actual binary selection instead of assuming one override controls both suites.

## Load only the needed domain reference

| Capability | Owner |
| --- | --- |
| Routes, backend dialects, media, management, WebSocket/capture | [endpoints](references/endpoints.md) |
| Analytic timing, scheduler/saturation, prefix cache, processes/content fetch | [latency and load](references/latency-and-load.md) |
| KServe/Riva, UDS, HTTPS and grpcs | [transports](references/grpc-and-transports.md) |
| Seeded HTTP/SSE faults, deterministic failure and request recording | [faults](references/error-injection.md) |
| Extended cache/audio/prediction/tool usage | [usage](references/usage-accounting.md) |
| Probabilistic calls and scripted live-agent fixtures | [tools](references/tool-calls.md) |
| Ground-truth response matching and adversarial formatting | [accuracy](references/accuracy.md) |
| Prometheus/OpenMetrics/backend/DCGM/node exporters | [telemetry](references/telemetry.md) |
| Alternative engines and narrow loopback throughput tools | [microbench tools](references/microbench-tools.md) |

Additional source-defined flags include auth/header fixtures, readiness delays,
fixed output/speculative-decode fields, trailing usage timing, SGLang incremental
output, Anthropic split usage, cache reporting, recorder capacity and scripted
Echo/delegate/bash/Codex bridge behavior. Confirm the selected engine/route supports
the exact feature before a claim. Blocking uses full-router fallback; io_uring has
only minimal non-hot-route coverage. Do not quote unsupported engine speed ratios.

## Tokenizer and credential boundaries

Normal corpus startup is offline. Optional request recording can use bundled
builtin/o200k_base accounting or explicitly download an HF tokenizer; grant network
and model revision authority first. Recorder tokenizer revision accepts only
`main`; a non-default revision or `trust-remote-code=true` is rejected explicitly
because neither an alternate pin nor remote-code execution is supported here.
AIPERF_MOCK_CORPUS_PATH selects local corpus input. Recorder bodies can contain
secrets and require explicit retention/disclosure scope. Mock auth is a test fixture,
not a production inference security guarantee.
