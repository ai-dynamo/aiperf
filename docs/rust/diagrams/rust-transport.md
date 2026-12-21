---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Endpoint and Transport Architecture
---

# Endpoint and Transport Architecture

This is the subsystem detail behind section 5 of the
[Native Rust Architecture Atlas](rust-high-level-architecture.md): how a
validated endpoint profile becomes a worker-local binding, how a turn becomes
wire bytes, and where the three wire protocols diverge and re-converge.

The layering rule: dialect binding and body planning stay above the wire crates
(they close over the run's segment arena), protocol mechanics live in the three
`rlib` wire crates, and everything below the protocol upgrade is one shared,
clock-free dial seam.

## 1. Endpoint preparation: registry lookup to dense worker binding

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
    accTitle: Flowchart for endpoint preparation from registry lookup to dense worker binding
    accDescr: A validated endpoint profile is prepared once per worker into a dense worker-local table, so the request path never takes a lock or resolves a registry name.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    PROFILE["Validated endpoint profile (input)"]:::src -->|"looked up in"| LOOKUP["Frozen endpoint registry: ID / alias / descriptor (store)"]:::store
    LOOKUP -->|"resolves"| FACTORY["Dialect factory (stage)"]:::stage
    FACTORY -->|"declares"| DESC["Canonical endpoint descriptor (contract)"]:::store
    FACTORY -->|"declares"| WSCAP["WebSocket capabilities, absent for non-WebSocket dialects (contract)"]:::store
    FACTORY -->|"prepares once per worker"| PREP["Endpoint preparation over validated config (stage)"]:::stage
    PREP -->|"yields"| PE["Prepared endpoint binding with immutable validated config (stage)"]:::stage
    PE -->|"registered in"| TABLE["Worker-local prepared endpoint table, built once per worker thread (store)"]:::store

    TABLE -->|"serves"| HOT["Hot path: dense index, no name lookup (result)"]:::out
```

Preparation happens once per worker, not once per request. The table is
worker-local so the request path never takes a lock or resolves a registry name,
and the `EffectiveEndpointConfig` inside a `PreparedEndpoint` is already
validated — a dispatch cannot fail configuration validation halfway through a
measured request.

## 2. Turn to wire body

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
    accTitle: Flowchart for turning a dataset turn into wire bytes
    accDescr: A dialect decides what the body is; one shared materializer turns the plan, stored segments, dynamic graph values, and overrides into wire bytes.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    TURN["Dataset turn or graph node (input)"]:::src -->|"viewed as"| PR["Borrowed identity-free turn view (data)"]:::src
    PR -->|"formatted by"| FMT["Dialect payload formatting (stage)"]:::stage
    FMT -->|"emits"| PLAN["Body plan: raw · fields · prebuilt (data)"]:::src

    PLAN -->|"materialized by"| MZ["Shared body materializer (stage)"]:::stage
    ARENA["Frozen segment store (store)"]:::store -->|"resolves content for"| MZ
    DYN["Dynamic graph channel values (input)"]:::src -->|"supply field values to"| MZ
    OVR["Per-dispatch overrides (input)"]:::src -->|"applied by"| MZ
    MZ -->|"produces"| BYTES["Wire request body (result)"]:::out

    PR -->|"WebSocket dialects only"| WSPREP["WebSocket operation preparation (stage)"]:::stage
    WSPREP -->|"yields"| WSOP["Prepared WebSocket operation: complete application messages (data)"]:::src
```

A dialect decides *what* the body is; the shared materializer decides *how* it
becomes bytes. That split is why adding a dialect never touches segment logic,
and why a transport never re-implements either. A non-WebSocket dialect's
default `prepare_ws_operation` returns an `InvalidConfig` naming the endpoint
rather than silently producing something unusable.

The body handed to a transport carries resolved wire data. `BodyPlan` may
reference segment data while materializing, but the transport-facing product
does not carry segment handles for the transport to resolve.

## 3. Three protocol branches over one prepared turn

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
    accTitle: Flowchart for three protocol branches over one prepared turn
    accDescr: A single projection site converts the runtime execution command into a dispatchable turn and fails closed; the three registered transports diverge at the wire and converge again at transport-neutral reduction and measurement.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    PT["Prepared turn: owned execution command (input)"]:::src -->|"projected once by"| PROJECT["Single projection site; fails closed on unresolved content (stage)"]:::stage
    PROJECT -->|"selects"| BR{"Registered transport? (decision)"}

    BR -->|"http"| HTTP["Clock-injected HTTP transport: HTTP/1 · h2c · UDS · TLS · SSE · SageMaker eventstream framing (stage)"]:::stage
    BR -->|"grpc"| GRPC["Clock-injected gRPC transport: KServe OIP · Riva ASR/TTS/NLP · SGLang runtime.v1 · vLLM frontend (stage)"]:::stage
    BR -->|"websocket"| WS["Native WebSocket transport: Responses and Realtime endpoints (stage)"]:::stage

    HTTP -->|"dials through"| CM["HTTP connection injection point (stage)"]:::stage
    GRPC -->|"dials through"| CC["gRPC channel injection point (stage)"]:::stage
    WS -->|"dials through"| SP["WebSocket socket injection point (stage)"]:::stage

    CM -->|"decoded wire records"| RED["Transport-neutral reduction (stage)"]:::stage
    CC -->|"decoded wire records"| RED
    SP -->|"decoded wire records"| RED
    RED -->|"reduced facts"| MEA["Worker-local measurement and record completion (result)"]:::out
```

Request execution has one projection module that projects a runtime execution
command onto a `DispatchableTurn`, and it fails closed with
`TurnProjectionError`. One projection site means the three transports cannot
drift on what a turn is.

Each transport exposes a connection-injection point above its dial. That is what
lets a test substitute an in-memory carrier and run the real transport on
`SimClock` virtual time rather than testing a mock of the transport.

## 4. The shared dial seam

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
    accTitle: Flowchart for the shared dial seam
    accDescr: One clock-free dial seam serves all three transports — retry with clock-driven linear backoff, a connect deadline, then dial TCP or UDS and upgrade to the protocol.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    CALLER["Transport caller: owns clock, deadline, retry, trace stamping (stage)"]:::stage -->|"drives"| RETRY["Connect retry: clock-driven linear backoff, bounded by the configured retry count (default 0) (stage)"]:::stage
    RETRY -->|"bounded by"| DEADLINE["Connect deadline (stage)"]:::stage
    DEADLINE -->|"invokes"| DIAL["Stream dialer over a dial target (stage)"]:::stage

    DIAL -->|"reads"| TARGET{"Dial target? (decision)"}
    TARGET -->|"UDS path set (unix)"| UDS["Unix-domain dial (stage)"]:::stage
    TARGET -->|"otherwise"| TCP["TCP dial: host · port · resolved addresses · proxy CONNECT · shared socket options (stage)"]:::stage
    TCP -->|"checks"| TLSD{"TLS configured? (decision)"}
    TLSD -->|"none"| S1["Plain TCP stream (data)"]:::src
    TLSD -->|"some"| S2["TLS-wrapped stream (data)"]:::src
    UDS -->|"yields"| S3["Unix-domain stream (data)"]:::src

    S1 -->|"feeds"| UPGRADE{"Protocol upgrade (decision)"}
    S2 -->|"feeds"| UPGRADE
    S3 -->|"feeds"| UPGRADE
    UPGRADE -->|"HTTP"| H["HTTP sender (result)"]:::out
    UPGRADE -->|"WebSocket"| W["WebSocket stream (result)"]:::out
    UPGRADE -->|"gRPC"| G["gRPC channel over a thread-safe connector (result)"]:::out
```

Two properties let one trait serve all three transports. Every dialed stream is
`Send`, because gRPC's bounds are non-negotiable and `TcpStream`, `UnixStream`,
`TlsStream`, and `DuplexStream` all satisfy it — so the strictest transport's
requirement costs the other two nothing. And the seam is **clock-free**:
`Rc<dyn Clock>` is deliberately `!Send`, so nothing gRPC must hold can carry
one. Deadlines, backoff, and trace stamping stay with the caller, which is where
all three transports already kept them.

HTTP composes `dial_uds`/`dial_tcp`/`wrap_tls` directly rather than calling
`StreamDialer::dial`, because it brackets DNS, TCP, and TLS with its own clock
to time each phase. Both paths run the same code. Routing gRPC through
`connect_with_connector` rather than letting tonic dial means UDS, proxy, and the
shared socket options apply to gRPC too.

`DuplexDialer` serves all three transports from one in-memory carrier. Its server
halves are deliberately not driven inside the dialer: a test server holds the
run's `Rc<SimClock>` and is therefore `!Send`, while the dialer must be `Send` to
sit in tonic's connector position.

## 5. Reduction and measurement: back to transport-neutral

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
    accTitle: Flowchart for reduction and measurement back to transport-neutral observation
    accDescr: Decoded wire records are reduced once into observer facts; one request observer contract feeds one native metrics observer per worker, which ingests one record per request.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    WIRE["Decoded wire records (input)"]:::src -->|"reduced by"| RD["Transport-neutral reduction: parse items · reconcile usage · accumulate response data and endpoint metrics · emit token observations · reconstruct assistant turns for continuation (stage)"]:::stage

    RD -->|"emits"| OBS["Request observer contract: arrival · admission · token · classified token · batched output tokens · usage · endpoint metric · terminal (stage)"]:::stage

    OBS -->|"drives"| NM["Native metrics observer, one per worker (stage)"]:::stage
    NM -->|"ingests"| ING["One record ingest per request (result)"]:::out
```

`RequestObserver` has no `Send`/`Sync` supertrait, which is what allows
worker-local `Rc<RefCell<_>>` observer state with no synchronization on the
per-token path. TTFT is the first token observation — sinks do not emit a
separate first-token event, so there is exactly one definition of when the first
token happened.

SSE is preserved as bytes until complete lines are available, because a UTF-8
code point may span network chunks. Endpoint `usage` is captured verbatim into
the `usage_*` metrics with absent fields left absent; visible token counts come
from client tokenization unless `use_server_token_count` makes `usage`
authoritative for them.

## 6. Where each concern lives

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
    accTitle: Flowchart for endpoint and transport ownership layering
    accDescr: Dialect binding and body planning stay above the wire crates because they close over the run's segment arena; the wire crates hold protocol mechanics only and share one dial seam and one transport vocabulary below.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    subgraph RT["Runtime side (ownership boundary)"]
        BIND["Dialect binding, prepared sinks, body plans over the run's segment arena (stage)"]:::stage
    end
    subgraph WIRE["Wire crates (ownership boundary)"]
        PROTO["Protocol mechanics only (stage)"]:::stage
    end
    subgraph SDK["Shared dial seam (ownership boundary)"]
        SEAM["Dial · retry · TLS · proxy · socket options · resolver · media tagging (stage)"]:::stage
    end
    subgraph CORE["Core transport vocabulary (ownership boundary)"]
        VOCAB["Dispatchable turns · request sinks · request observers · projection · reduction · measurement (contract)"]:::store
    end

    BIND -->|"binds prepared sinks against"| PROTO
    PROTO -->|"dials through"| SEAM
    BIND -->|"consumes"| VOCAB
    PROTO -->|"implements"| VOCAB
```

The wire crates cannot hold a `PreparedEndpoint`, because a prepared endpoint's
body plan closes over the run's segment arena. That single constraint is why
the prepared sinks stayed in `aiperf-engine` when the wire crates were split
out, and it keeps the wire crates reusable by anything that can produce bytes.

## Code evidence

- Endpoint factory and prepared-endpoint seams: the core crate's endpoint
  registry, which holds the factory trait, the prepared-endpoint trait and the
  worker-local prepared table.
- Body plan kinds and materializer: the core crate's segment-store body-plan
  module, covering both the plan kinds and the shared materializer.
- Single projection site: the core crate's request-execution projection module.
- HTTP sink contract: the engine crate's HTTP transport sink contract.
- gRPC sink contract: the engine crate's gRPC transport sink contract.
- WebSocket execution: the engine crate's WebSocket execution module.
- Dial seam rationale and implementation: the core crate's transport SDK dial
  module, whose header states the rationale and whose body carries the
  implementation.
- Connect retry: the core crate's transport SDK retry module.
- Reduction and measurement: the core crate's request-execution reduction and
  measurement modules.
- Observation vocabulary: the core crate's shared exchange vocabulary.
