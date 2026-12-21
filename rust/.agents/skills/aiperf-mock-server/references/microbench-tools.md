<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Narrow transport microbenchmarks

Read actual tools under `crates/mock-server/tools/` and any existing benchmark
results before proposing a library/engine comparison. Commit inputs before any
rustc/Cargo build, format first, and use owned binaries/logs/ports rather than
shared fixed /tmp executable paths. Source-only skill edits do not need these builds.

| Tool/mode | Scope and limitations |
| --- | --- |
| fastmock.rs | Std-only fixed-response TCP helper, directly rustc-built; accept threads and Linux reuse-port processes, not realistic inference |
| fastclient.rs | Std-only persistent HTTP/1 load generator with measured framing; verify it is not the bottleneck |
| tools/fastmock-uring/ | Separate monoio/io_uring comparison project; read its manifest/README, not a single-file rustc command |
| --ludicrous-speed / --plaid | Fixed-response bypass inside the normal binary; no general routes, token rendering, latency or inference behavior |
| --blocking | Real fast HTTP paths plus full Axum-router fallback; implies fast; verify feature support on the chosen path |
| --uring | Feature-gated io_uring engine with minimal non-hot fallback, not blocking's full route coverage |

No engine speed ranking is universal. The independent fastmock twin is a different
workload from full-server routing. Measure matched cores/threads, CPU affinity,
connections, request/response shape, metrics state, compiler/profile/features,
transport, warmup and duration. Label deep pipelining as retirement ceiling rather
than representative client RPS; pipeline=1 and independent concurrency are distinct
conditions. Preserve raw trial values and both server/client CPU evidence.

The mock --processes balancer reexecutes the full mock and adds a splice hop; it
does not launch a standalone fastmock binary. A hardcoded fast response can mask
missing request parsing or route behavior, so include distinguishing payload/route
controls before calling a benchmark end-to-end. A throughput figure alone cannot
prove realistic model behavior, error handling, telemetry or tokenizer work.

Verify liveness/startup and exact process identities, then capture real terminal
outcomes and retain failed attempts. Clean only owned processes/resources. Record
reproducible library/runtime findings with their exact conditions, and append
re-runs instead of overwriting an earlier durable result.
