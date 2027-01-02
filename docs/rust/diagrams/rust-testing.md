---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Test and Mock Target Architecture
---

# Test and Mock Target Architecture

`aiperf-mock-server` is a deterministic inference server, and the E2E and
dry-run harnesses exercise the public binary against it. This is the subsystem
detail behind the test-ecosystem section of the
[Native Rust Architecture Atlas](rust-high-level-architecture.md).

Two boundaries define this area. The mock server is **not** part of runtime
composition — it depends on `aiperf-core` for the clock, CPython-compat,
exchange-model, rng and tokenizers modules (with the `hub-download` feature)
and on `aiperf_core::grpc_protocols` for the KServe OIP v2, Riva, and SGLang
provider contracts (`grpc-kserve`, `grpc-riva`, and `grpc-sglang` features),
deliberately not `aiperf_engine::runtime`, so it carries none of the engine
runtime's exporter/telemetry/parquet/distributed weight. And both harnesses test
the **binary and its artifacts**, not runtime internals.

## 1. Harness topology

```mermaid
---
config:
  theme: base
  look: classic
  themeVariables:
    lineColor: '#183153'
    nodeTextColor: '#183153'
    edgeLabelBackground: '#FFFFFF'
    clusterBkg: '#FFFFFF'
    titleColor: '#183153'
---
flowchart TB
    accTitle: Flowchart for the test harness topology
    accDescr: Cargo exposes one exact built aiperf binary to both harnesses; E2E pairs it with an in-process mock server and JSON artifact inspection, and dry-run runs it socket-free under a virtual clock with per-run isolated artifacts.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    MAKE["Make targets test-e2e-rust and test-dry-run-rust (input)"]:::src -->|"build and expose via CARGO_BIN_EXE_aiperf"| E2E_BIN["Exact Cargo-built binary for E2E (input)"]:::src
    MAKE -->|"build and expose via CARGO_BIN_EXE_aiperf"| DRY_BIN["Exact Cargo-built binary for dry-run (input)"]:::src

    subgraph E2E["E2E harness (test target)"]
        MOCK["In-process mock server on loopback (stage)"]:::stage
        SUB["aiperf run as a subprocess (stage)"]:::stage
        ART["Artifact tree inspected as JSON (result)"]:::out
        MOCK -->|"serves deterministic responses to"| SUB
        SUB -->|"writes the artifact tree inspected by"| ART
    end

    subgraph DRY["Dry-run harness (test target)"]
        CLOCK["Socket-free --dry-run execution under a virtual clock (stage)"]:::stage
        TEMP["Isolated temporary artifact directory per run (store)"]:::store
        CLOCK -->|"writes each run into"| TEMP
    end

    E2E_BIN -->|"supplies the subprocess under test to"| E2E
    DRY_BIN -->|"supplies the subprocess under test to"| DRY
```

Both CLI-owned integration targets compile alongside the native `aiperf`
binary, and Cargo exposes that exact artifact through
`CARGO_BIN_EXE_aiperf`. Neither harness searches `target/`: silently
selecting a stale binary would report passes for code that was never compiled.

## 2. Mock server surface

```mermaid
---
config:
  theme: base
  look: classic
  themeVariables:
    lineColor: '#183153'
    nodeTextColor: '#183153'
    edgeLabelBackground: '#FFFFFF'
    clusterBkg: '#FFFFFF'
    titleColor: '#183153'
---
flowchart TB
    accTitle: Flowchart for the mock server target surface
    accDescr: One standalone target serves OpenAI-compatible HTTP, gRPC, WebSocket, TLS, and Unix-socket listeners while simulating metrics and telemetry, answering accuracy fixtures, capturing raw requests, and hosting observability receivers.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    MS["aiperf-mock-server binary (stage)"]:::stage
    MS -->|"serves"| API["OpenAI-compatible HTTP APIs (stage)"]:::stage
    MS -->|"serves"| GRPC["gRPC targets: KServe OIP v2, Riva, and SGLang (stage)"]:::stage
    MS -->|"serves"| WS["WebSocket routes (stage)"]:::stage
    MS -->|"terminates"| TLS["TLS for HTTPS and grpcs (stage)"]:::stage
    MS -->|"listens on"| UDS["Unix-domain sockets (stage)"]:::stage
    MS -->|"simulates"| PROM["Multi-backend Prometheus metrics (stage)"]:::stage
    MS -->|"simulates"| DCGM["DCGM telemetry (stage)"]:::stage
    MS -->|"answers from"| ACC["Accuracy-dataset fixtures (input)"]:::src
    MS -->|"records into"| CAP["Opt-in bounded raw-request capture (store)"]:::store
    MS -->|"hosts"| OBS["In-memory OTLP / MLflow / W&B receiver mocks (result)"]:::out
```

The observability receivers are what let exporter tests be end-to-end: a run can
export to OTLP, MLflow, or W&B and the harness inspects what actually arrived,
rather than asserting that an exporter was called.

## 3. Deterministic response generation

```mermaid
---
config:
  theme: base
  look: classic
  themeVariables:
    lineColor: '#183153'
    nodeTextColor: '#183153'
    edgeLabelBackground: '#FFFFFF'
    clusterBkg: '#FFFFFF'
    titleColor: '#183153'
---
flowchart LR
    accTitle: Flowchart for deterministic response generation
    accDescr: A request flows through bounded character tokenization, deterministic generation, token budgets, and a configurable latency model, while seeded random streams drive deterministic error injection.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    REQ["Request (input)"]:::src -->|"prompt text"| TOK["Character-based tokenization with bounded caching (stage)"]:::stage
    TOK -->|"token counts"| GEN["Deterministic generation (stage)"]:::stage
    GEN -->|"generated tokens"| BUDGET["Token budgets and reasoning-token accounting (stage)"]:::stage
    BUDGET -->|"budgeted token stream"| LAT["Configurable latency model (stage)"]:::stage
    LAT -->|"timed response"| RESP["Response (result)"]:::out

    SEED["Seeded random streams for telemetry and errors (input)"]:::src -->|"decide per-request failures"| ERR["Deterministic error injection (stage)"]:::stage
    ERR -->|"injects seeded failures into"| RESP
```

Determinism is what makes generated-token timing assertions possible: fixed TTFT
and ITL with jitter coefficients at zero, pinned tokenizer and lengths, and
analytic scheduling produce values a test can assert with a narrow
transport-overhead tolerance.

## 4. The batching scheduler model

```mermaid
---
config:
  theme: base
  look: classic
  themeVariables:
    lineColor: '#183153'
    nodeTextColor: '#183153'
    edgeLabelBackground: '#FFFFFF'
    clusterBkg: '#FFFFFF'
    titleColor: '#183153'
---
flowchart TB
    accTitle: Flowchart for the mock server batching scheduler model
    accDescr: A global decode loop admits a bounded number of decoders per tick beside a separately bounded prefill pool, producing a real saturation knee and, with goodput collapse enabled, a throughput decrease past it.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    PRE["Separate prefill chunk pool with a per-step bound (stage)"]:::stage -->|"competes for each tick of"| LOOP["Global decode loop ticking on a fixed step interval (stage)"]:::stage
    LOOP -->|"admits up to the max batch size of decoders per tick"| ADMIT["Bounded per-tick decoder admission (stage)"]:::stage
    ADMIT -->|"wakes each parked waiter with the step index"| WAIT["Request waiters parked on one-shot channels (stage)"]:::stage
    CANCEL["Cancellation or shutdown (input)"]:::src -->|"drops the sender, waking"| WAIT
    ADMIT -->|"produces"| KNEE["Throughput-versus-concurrency saturation knee near the max batch size (result)"]:::out
    KNEE -->|"with goodput collapse enabled, turns into"| COLLAPSE["Falling tokens per second beyond the knee (result)"]:::out
```

This models the dominant first-order behavior of a continuous-batching LLM
server. It matters because a mock with constant latency cannot exercise the
client's behavior near saturation — and saturation is exactly where load
generators tend to be wrong.

## 5. Prefix-cache model

```mermaid
---
config:
  theme: base
  look: classic
  themeVariables:
    lineColor: '#183153'
    nodeTextColor: '#183153'
    edgeLabelBackground: '#FFFFFF'
    clusterBkg: '#FFFFFF'
    titleColor: '#183153'
---
flowchart TB
    accTitle: Flowchart for the prefix-cache model
    accDescr: Chain-hashed blocks make identical prefixes hit and identical blocks at different offsets miss; resident leading runs skip prefill, and a capacity-bounded cache with an SGLang-style eviction policy ages prefixes cold.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    PROMPT["Prompt (input)"]:::src -->|"splits into fixed-size blocks"| HASH["Chain hashing: each block hash folds in every preceding block (stage)"]:::stage
    HASH -->|"gives an identical prefix identical block hashes"| LOOKUP["Lookup of the longest resident leading run (stage)"]:::stage
    LOOKUP -->|"serves the cached prefix, skipping prefill"| TTFT["Lower time to first token (result)"]:::out
    LOOKUP -->|"reports the cached count as usage.prompt_tokens_details.cached_tokens"| REPORT["Cached-token usage reporting (result)"]:::out
    HASH -->|"inserts the request's blocks into"| CACHE["Capacity-bounded prefix cache (store)"]:::store
    CACHE -->|"ages out"| COLD["Cold prefix stops hitting (result)"]:::out
    EVICTION["--prefix-cache-eviction-policy with SGLang --radix-eviction-policy semantics (input)"]:::src -->|"selects victim order for"| CACHE
```

Chain hashing is what makes the model behave like a real KV cache rather than a
block-set intersection: a shared prefix hits, but the same block appearing at a
different offset does not.

## 6. Scaling the target

```mermaid
---
config:
  theme: base
  look: classic
  themeVariables:
    lineColor: '#183153'
    nodeTextColor: '#183153'
    edgeLabelBackground: '#FFFFFF'
    clusterBkg: '#FFFFFF'
    titleColor: '#183153'
---
flowchart TB
    accTitle: Flowchart for scaling the mock target across processes
    accDescr: The parent re-executes health-gated single-process children and forwards whole connections round-robin without parsing HTTP, which spreads keep-alive connections evenly only at or above the backend count.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    NPROC["--processes N (input)"]:::src -->|"re-executes"| CHILDREN["N single-process children on loopback ports (stage)"]:::stage
    CHILDREN -->|"health-gated before serving behind"| FRONT["One public TCP frontend (stage)"]:::stage
    FRONT -->|"forwards each connection round-robin"| RELAY["Transport-transparent byte relay that never parses HTTP (stage)"]:::stage
    RELAY -->|"passes through untouched"| PASSTHRU["HTTP/1.1 keep-alive, HTTP/2, and SSE (result)"]:::out
    RELAY -->|"presents to clients"| ONEFRONT["One OpenAI-compatible frontend (result)"]:::out
    FRONT -->|"balances per connection, not per request"| PERCONN["No backend connection pool or HTTP awareness needed (result)"]:::out
    PERCONN -->|"spreads about C keep-alive connections evenly while C is at least N"| REGIME["Even spread in the intended regime; below it some backends idle (result)"]:::out
```

The per-connection choice is stated with its limitation, which is the right way
to document a heuristic: it is correct in the intended regime and explicitly not
below it.

## 7. `--ludicrous-speed`

```mermaid
---
config:
  theme: base
  look: classic
  themeVariables:
    lineColor: '#183153'
    nodeTextColor: '#183153'
    edgeLabelBackground: '#FFFFFF'
    clusterBkg: '#FFFFFF'
    titleColor: '#183153'
---
flowchart LR
    accTitle: Flowchart for the ludicrous-speed bypass server
    accDescr: The bypass replaces the real mock server with a blocking thread-per-accept server that answers every request with one pre-built static payload, removing all server-side work including the async runtime.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    FAST["--ludicrous-speed (input)"]:::src -->|"replaces the real mock server entirely"| REPLACE["Fixed-response bypass server (stage)"]:::stage
    REPLACE -->|"runs without the async runtime"| NOASYNC["Blocking sockets with a thread-per-accept loop (stage)"]:::stage
    NOASYNC -->|"avoids"| WHY["Scheduling overhead the bypass exists to remove (result)"]:::out
    REPLACE -->|"answers every request with"| STATIC["One pre-built static payload (store)"]:::store
    STATIC -->|"serves one fixed SSE stream in the --plaid-endpoint shape for"| S1["Anything other than a bare GET (result)"]:::out
    STATIC -->|"serves a static model list for"| S2["GET requests (result)"]:::out
    REPLACE -->|"omits"| NONE["Latency simulation, routing, token rendering, and endpoint dispatch (result)"]:::out
```

This exists to measure the *client*. When the question is how fast AIPerf itself
can issue and account for requests, any server-side work is noise — so the
bypass removes all of it, including the async runtime.

## 8. Verification requirements this ecosystem serves

```mermaid
---
config:
  theme: base
  look: classic
  themeVariables:
    lineColor: '#183153'
    nodeTextColor: '#183153'
    edgeLabelBackground: '#FFFFFF'
    clusterBkg: '#FFFFFF'
    titleColor: '#183153'
---
flowchart TB
    accTitle: Flowchart for the verification requirements the test ecosystem serves
    accDescr: New user-visible behavior requires an end-to-end test inspecting raw per-record output against a deterministic mock-server configuration, and timing tests pin TTFT, ITL, tokenizer, and lengths so per-record assertions hold within a narrow tolerance.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    NEW["New endpoint, metric, transport, dataset, distributed, graph, streaming, or fold behavior (input)"]:::src -->|"must ship with"| REQ["End-to-end test inspecting raw per-record output against a deterministic mock-server configuration (stage)"]:::stage
    REQ -->|"is not satisfied by"| NOT["Unit tests and summary-only checks (result)"]:::out

    TIM["Generated-token timing tests (input)"]:::src -->|"pin"| T1["Fixed TTFT and ITL with jitter coefficients at zero and analytic scheduling (stage)"]:::stage
    TIM -->|"pin"| T2["Tokenizer, input length, and output length (stage)"]:::stage
    TIM -->|"assert"| T3["TTFT, generated-token ITL, and request latency within a narrow transport-overhead tolerance (result)"]:::out
    TIM -->|"exclude"| T4["Terminal usage and [DONE] frames from generated-token ITL (stage)"]:::stage
    TIM -->|"assert per record"| T5["Input length, output length, model, streaming mode, response content, status, and errors (result)"]:::out
```

The per-record requirement is the load-bearing one. A summary can be right while
every individual record is wrong — averaging hides exactly the class of bug these
tests exist to catch.

## Code evidence

The mock server is a standalone crate: its own manifest, entry point, router,
listeners and TLS setup, token generation, batching scheduler, prefix cache,
process balancer, fast-mock bypass, request capture and observability receivers
are the code behind every section above, alongside the shared E2E and dry-run
harness helpers.
