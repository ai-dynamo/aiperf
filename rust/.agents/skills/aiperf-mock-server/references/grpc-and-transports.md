<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# gRPC, UDS and TLS fixtures

Mock owners are `crates/mock-server/src/{grpc,grpc/riva,grpc/sglang,listener,tls,main,config}.rs`.
Native client behavior belongs to the HTTP wire and transport SDK modules in
`crates/core` (`transport_http_wire`, `transport_sdk`) and the gRPC wire module in
`crates/engine` (`grpc_wire`).

## KServe and Riva

--grpc-port opens an additional HTTP/2 listener sharing AppState with the HTTP
frontend. KServe v2 supports unary ModelInfer, server-streaming ModelStreamInfer
and readiness methods. --grpc-behavior auto/text/rankings/images selects tensor
behavior; auto uses actual input tensor names. --grpc-embedding-dim returns a
deterministic unary FP32 embedding tensor rather than streamed text. Choose the
matching registered kserve_v2_* endpoint and grpc transport, not HTTP routes with
a grpc URL alone.

Riva method paths on the same listener cover unary/bidi ASR, unary/streaming TTS,
natural query, text/token classification, transform/punctuation and intent/entity
analysis. Read the canned constants and actual protobuf method/response shapes in
grpc/riva.rs. Test transcript/finality, PCM chunks or NLP fields as appropriate,
not merely gRPC status. `crates/aiperf/tests/e2e/test_kserve.rs` and test_riva.rs own
current native examples. Multi-process L4 mode warns and skips gRPC/UDS listeners;
HTTP success there does not verify these transports.

SGLang runtime.v1 methods on the same listener cover unary HealthCheck and
server-streaming Generate/TextGenerate (grpc/sglang.rs), mirroring the upstream
framing: per-token frames, `finished = true` on the final token, a meta_info
subset (plain values; upstream JSON-encodes every value), cumulative vs
incremental from --sglang-incremental-streaming-output. Test raw
frames and completion counts, not merely gRPC status; test_sglang_grpc_endpoint.rs
owns current native examples.

## Unix sockets

--uds binds an HTTP/1.1 Unix socket alongside TCP, with stale-socket versus
non-socket handling from the listener source. Use an owned unique socket path;
inspect before any removal. Native Config-v2 `endpoint.udsPath` flows through
`crates/core/src/config/model/endpoint.rs` and runtime registry to HTTP client config.

Keep a normal HTTP endpoint URL for request path/Host. The current test_uds.rs
proof uses a deliberately closed TCP port, udsPath and waitForModelTimeout: 0.0,
then checks raw successful records: a live TCP fallback could otherwise mask an
unused socket. Direct socket clients cover the listener, not the public CLI path.

## HTTPS and grpcs

Explicit --tls-cert/--tls-key PEM pairing takes precedence; supplying only one
is invalid. --tls-self-signed creates an in-memory local test certificate. HTTPS
supports h2/http1 ALPN; the TLS gRPC listener uses h2. Confirm actual certificate,
listener and client selection instead of inferring TLS from a URL string.

Native sslVerify false is an explicit insecure local-test opt-in supported by
both HTTP and grpcs. The gRPC mechanism is DialerConnector plus transport-sdk
client_config in `crates/engine/src/grpc_wire/transport.rs`. Preserve secure defaults and include a
verification-enabled rejection/control when claiming trust behavior.

`crates/aiperf/tests/e2e/test_tls.rs` exercises real CLI handshakes and raw artifacts;
`crates/mock-server/tests/integration/tls_integration.rs` adds listener/ALPN coverage. A direct
handshake alone does not prove the complete benchmark path. Keep timing tolerances
explicit for TLS overhead and never reuse insecure settings for unrelated hosts.
