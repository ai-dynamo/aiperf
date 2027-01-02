---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Live View Architecture
---

# Live View Architecture

The live view is one projection over one wire family. A sweep's truth lives in
the controller; `aiperf_results::live_view` holds the renderer-neutral reduction of what
the controller actually observed, `SweepEventV2` is the only way a fact reaches
it, and the browser renders the operator UI's own sweep page rather than a
second implementation of it. This is the subsystem detail behind the sweep
live-view nodes of the
[Native Rust Architecture Atlas](rust-high-level-architecture.md).

The design goal is that no stage can quietly invent a fact: a coordinate, a
count or a statistic that the producer did not state is absent, never defaulted.

Each figure names elements by architectural role; the code symbols and file
paths behind them are in the prose and in the [Code evidence](#code-evidence)
section, never in the figure.

## 1. One wire family, two producers, one reducer

Both producers build the same `SweepEventV2` frames and hand them to the same
decode-and-translate pipeline, so the serving side never sees a producer's own
values — only what the contract decoded and validated.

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
    accTitle: Flowchart for the sweep live-view frame pipeline
    accDescr: Two producers emit the same SweepEventV2 wire family into one strict decode-and-translate pipeline; every loss is counted and logged, and the reducer maintains one renderer-neutral view.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    LIVE["Local sweep host (source)"]:::src -->|"encodes one SweepEventV2 frame"| EMIT["Non-blocking frame emission (stage)"]:::stage
    EMIT -->|"queues the frame; never blocks"| Q["Bounded frame queue, capacity 4096 (store)"]:::store
    EMIT -.->|"counts a full or disconnected queue"| DROPS["Observation-loss accounting, counted and logged (store)"]:::store
    Q -->|"delivers frames in emission order"| DRAIN["Frame drain loop (stage)"]:::stage
    DRAIN -->|"reads the next frame"| DECODE{"Strict frame decode (decision)"}
    DECODE -->|"malformed frame counted"| DROPS
    DECODE -->|"decoded event"| XLT["Sweep frame translator (stage)"]:::stage
    XLT -->|"untranslatable fact counted"| DROPS
    XLT -->|"emits renderer-neutral observations"| APPLY["Observation application and publish (stage)"]:::stage
    APPLY -->|"folds each observation"| RED["Sweep reducer (stage)"]:::stage
    RED -->|"maintains"| VIEW["Renderer-neutral sweep view (store)"]:::store

    KUBE["Cluster sweep fold over stored rows (source)"]:::src -->|"encodes frames at request time"| REDUCE["Request-time batch reduction (stage)"]:::stage
    REDUCE -->|"runs the same decode and translate pipeline"| VIEW
```

Emission never blocks. A full or disconnected queue is a counted, logged
observation loss rather than a stall of the sweep loop, and the same is true of
a frame the contract refuses to encode. The cluster fold is a request-time
re-read of stored rows rather than a live stream, so it runs the identical
pipeline synchronously and serves a fresh snapshot instead of a diff chain.

On the local path, `SweepLivePublisher` encodes each `SweepEventV2` and hands
the frame to `LiveWebServer::emit_sweep_frame`, which queues it on the bounded
frame channel (capacity 4096) through `SweepFrameSender::emit`. The drain
thread (`spawn_sweep_frame_drain`) decodes each frame with the strict
`decode_sweep_event`, translates it through `SweepFrameTranslator`, and folds
the resulting observations through the server's shared projection state into
`SweepReducer::apply`, which maintains the renderer-neutral `SweepView`.
(`LiveWebServer::apply_sweep_observation` is the test-only twin of that seam;
production facts cross the frame ingest.) Every loss — encode refusal, a full
or disconnected queue, a malformed frame, an untranslatable fact — lands in
the same `SweepFrameDrops` accounting. On the cluster path,
`sweep_snapshot_frames` encodes the stored rows and `reduce_sweep_frames` runs
the same decode-and-translate pipeline at request time.

## 2. Where a trial's cell coordinate comes from

This is the rule the projection is built around, and the one that is easy to get
wrong: a trial frame names its cell by the cell's **opaque identity**, not by an
ordinal. The translator resolves that identity against the cell map its
`sweep_cell` frames built (`SweepFrameTranslator::cell_ordinal`), and a frame it
cannot place contributes nothing — one counted `gap()` — rather than a guessed
coordinate.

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
    accTitle: Flowchart for trial cell-coordinate resolution
    accDescr: A trial frame names its cell by opaque identity; the translator recalls the cell's plan ordinal or counts a gap, so counters and statistics always land in the same cell.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    CELL["sweep_cell frame: declares cell identity and plan ordinal (input)"]:::src -->|"inserts into the cell map"| MAP["Cell identity-to-ordinal map (store)"]:::store
    TRIAL["sweep_trial frame: names its cell by identity (input)"]:::src -->|"asks for the cell's ordinal"| LOOKUP{"Cell identity known? (decision)"}
    MAP -->|"recalls the plan ordinal"| LOOKUP
    LOOKUP -->|"cell frame never arrived"| GAP["Counted untranslatable gap (store)"]:::store
    GAP -->|"emits no observation: no row, no count, no statistic"| NOTHING["Frame contributes nothing (result)"]:::out
    LOOKUP -->|"identity known"| PLACE["Terminal observation placed at the recalled coordinate (stage)"]:::stage
    PLACE -->|"looks up the trial row"| ROW["Trial row lookup: insert if absent, never re-home (stage)"]:::stage
    ROW -->|"credits completed, failed and cancelled to the row's own cell"| COUNT["Per-cell terminal counters (store)"]:::store
    ROW -->|"pools headline values by the row's own cell"| POOL["Cell statistics: authoritative and provisional, never mixed (stage)"]:::stage
    COUNT -->|"counters keyed by that same cell"| SAME["One cell holds both the counts and the statistics (result)"]:::out
    POOL -->|"statistics keyed by that same cell"| SAME
```

An admission resolves its cell the same way, so the two paths agree by
construction. Two consequences are load-bearing:

- The count is credited to **the row's own coordinate**, not to the coordinate
  the latest frame named. `trial()` keeps an existing row where it already was,
  so crediting the frame's coordinate would let a producer fault split a trial's
  count from its statistics. Both consumers key on that row coordinate:
  `record_terminal` credits the terminal counters to `row.cell_index`, and
  `recompute_cells` pools the headline into `row.cell_index`.
- A child whose *admission* was lost but whose cell is known is still placed
  correctly, because the terminal carries its own coordinate.

## 3. Serving, and the operator's own page

The projection is served as paged snapshots and keyed diffs under one schema,
and the browser page is the operator's, not a reimplementation.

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
    accTitle: Flowchart for live-view serving and the operator's sweep page
    accDescr: The projection is served as paged snapshots and keyed diffs over one versioned subprotocol, and the browser renders the operator's own sweep page through a single projection adapter.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    VIEW["Renderer-neutral sweep view (store)"]:::store -->|"supplies the current cut"| SNAP["Paged snapshot assembly (stage)"]:::stage
    VIEW -->|"resumes from the client cursor"| JOIN["Subscriber join (stage)"]:::stage
    SNAP -->|"snapshot_begin, parts, snapshot_end under schema aiperf.live.view/1"| WS["Loopback HTTP + WebSocket, subprotocol aiperf.live.view.v1 (stage)"]:::stage
    JOIN -->|"replays the keyed diff chain"| WS
    WS -->|"streams projection frames"| ADP["Projection adapter (stage)"]:::stage
    ADP -->|"builds the helpers' inputs"| PAGE["Sweep page shell (result)"]:::out
    PAGE -->|"composes"| PURE["Pure presentation block (result)"]:::out
    PAGE -->|"composes"| HELP["Presentation helpers (result)"]:::out
    OP["Operator UI sweep page (source)"]:::src -.->|"pure block sliced verbatim"| PURE
    OP -.->|"helpers copied verbatim"| HELP
    GUARD["Presentation parity test (stage)"]:::stage -.->|"pins the copies together"| PURE
    GUARD -.->|"pins the copies together"| HELP
```

The snapshot body (`snapshot_body`) pages the current cut under schema
`aiperf.live.view/1`; a subscriber joins through `LiveProjection::join`, which
resumes the keyed diff chain from the client's cursor. Both ride one loopback
HTTP + WebSocket surface under subprotocol `aiperf.live.view.v1`. On the
browser side, `sweep-projection.js` is the single adapter from the projection
to the page helpers' inputs; `sweep-detail.js` is the page shell, composing the
pure presentation block (`sweep-detail-pure.js`) and the helpers
(`sweep-detail-helpers.js`).

The page's pure block and its helpers are ported verbatim from the operator UI's
own page sources, and a dashboard presentation parity test pins the
copies together, so the two pages cannot diverge silently. Everything that
differs between a local sweep and a cluster sweep lives in the single adapter,
which builds those helpers' inputs from the projection instead of from the
operator's Kubernetes REST responses. The operator's navigation shell is still
rendered for fidelity, but only the sweep destination is live: the rest are
named and explained rather than linked, because a local sweep is one subject
served by one listener and has no fleet to navigate.

## Code evidence

- Producers: `SweepLivePublisher` in the aiperf crate's local sweep host, with
  its encode-and-ship seam, and `sweep_snapshot_frames` in the aiperf crate's
  Kubernetes role glue.
- Frame ingest: `LiveWebServer::emit_sweep_frame` in the aiperf crate's live web
  server; the fold-and-publish seam is `Shared::apply_sweep_observation`, with
  `LiveWebServer::apply_sweep_observation` its test-only twin.
- Serving-side pipeline: the aiperf crate's live web projection module — bounded
  channel capacity 4096, `SweepFrameDrops`, `SweepFrameSender::emit`,
  `spawn_sweep_frame_drain`, `reduce_sweep_frames`, and `SweepFrameTranslator`
  with `gap`, `cell_ordinal` and `translate`.
- Reducer and view: the results crate's live view sweep module — `SweepView`,
  `SweepReducer::apply`, `trial`, `record_terminal` and `recompute_cells`.
- Serving: `LiveProjection::join` and `snapshot_body` in the aiperf crate's live
  web server; the schema and subprotocol constants live in the results crate's
  live view schema module.
- Sweep wire family: the `sweep_cell`, `sweep_trial` and `sweep_cell_complete`
  kind strings in the core crate's sweep run event protocol.
- Browser page: the aiperf crate's dashboard pages (`sweep-projection.js`,
  `sweep-detail.js`, `sweep-detail-pure.js`, `sweep-detail-helpers.js`) ported
  from the operator UI's page sources, pinned by the dashboard presentation
  parity test.
