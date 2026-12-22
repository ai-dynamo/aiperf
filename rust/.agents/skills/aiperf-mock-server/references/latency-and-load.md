<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Timing, load and content fetch

Read `crates/mock-server/src/config.rs`, latency/scheduler/cache implementations
and handlers for exact defaults and selected-mode interactions. The current
defaults are analytic TTFT 20 ms and ITL 5 ms. Fast zeros latency and bypasses
scheduler/prefix cache; a fast smoke is not realistic timing proof.

## Select a model

| Model | Important controls |
| --- | --- |
| Analytic | --ttft/--itl, TTFT per input token and concurrency-squared, ITL per output token and concurrency, separate jitter CVs |
| Step scheduler | --scheduler-enabled, step-ms/max-batch-size, prefill chunks per step/request and tokens per chunk |
| Scheduler variability | prefill-work/admit-jitter CV, throughput exponent/reference occupancy, goodput-collapse threshold/slope/floor |
| Prefix cache | disable-prefix-cache, block size/capacity, forced hit rate, latency-aware effect and eviction policy |
| Non-LLM latency | embedding base/per-input, ranking base/per-passage, image-retrieval base/per-image |

Scheduler mode replaces analytic load terms; fast disables both scheduler and
cache. Cache reporting and latency-aware savings are separate: reported hits need
not change measured TTFT. A forced hit fraction is an injected seam, not proof of
content-addressed prefix reuse. Capacity/eviction tests must actually exceed the
selected cache window and inspect the policy's distinguishing output.

For deterministic timing proof fix TTFT/ITL, zero jitter, exact ISL/OSL distributions,
seed and tokenizer identity, and explicit scheduler/cache state. Inspect raw
first/generated-token timing and counts. Terminal usage/completion frames are not
generated tokens for ITL. Expected request latency approximately TTFT+(OSL-1)*ITL
still has transport/scheduler overhead; use justified tolerances, not a timing-only
summary. A seeded server does not remove external scheduling noise.

Native timing uses the runtime Clock implementation (`aiperf_core::clock::sleep_ns`);
Linux timerfd and non-Linux fallback have different precision. Do not infer platform
behavior from the same nominal nanosecond API or promise a universal resolution.

## Content-server exercise

Media URLs are opaque by default. --fetch-content-urls opts into network fetches;
read the current fetch client, supported scheme behavior and timeout before use.
The current plain-HTTP connector does not make an authored https URL a successful
fetch. Best-effort parse/connect/timeout failure can yield zero fetched bytes while
the mock response still succeeds. Fast is independent of this network opt-in.

Use distinct mock/content-server ports and owned content/artifact directories.
Inspect actual content-server request-correlated media records, fetched-byte metric,
per-media indices, matching request IDs and unmatched count. A URL in a body or
inference exit 0 alone does not prove fetching, byte count or media latency output.
Downloading remote content requires separate authority; never let fixture URLs
silently reach unrelated services.

## Processes and load claims

--processes N uses an L4 per-connection round-robin balancer and child servers,
not per-request routing. Auto worker division is max(1,nproc/processes) per child;
explicit worker settings apply per child. Confirm total threads/processes and
actual connection distribution before interpreting saturation. Below N connections
some children can idle. gRPC and UDS are warned-and-skipped in this mode.

Retain parent/child identity, startup/health and terminal status; do not stop a
foreign listener because a chosen port is busy. Engine/cache/metrics differences,
load-generator saturation, pipelining and co-tenants affect throughput. Record
comparability and raw results; do not quote one measured speed ratio as a generic
server property. Use [microbench-tools.md](microbench-tools.md) for narrow engines.
