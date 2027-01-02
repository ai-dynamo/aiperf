---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Distributed Execution Architecture
---

# Distributed Execution Architecture

This is the subsystem detail behind section 12 of the
[Native Rust Architecture Atlas](rust-high-level-architecture.md): how one
protocol-v2 run becomes a controller plus N worker-group processes, and how
their results become a report byte-identical to the single-process run.

The whole design turns on one claim: **a distributed run's report must be
byte-identical to the same run executed as one worker group.** Every ordinal,
merge path, and issuance rule below exists to make that true rather than
approximately true.

Each figure names elements by architectural role; the code symbols and module
roles behind them are in the prose and in the [Code evidence](#code-evidence)
section, never in the figure.

## 1. Promotion and roles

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
    accTitle: Flowchart for controller promotion and distributed roles
    accDescr: A runner child either executes in-process or becomes the controller; and the selected launcher decides how worker-group processes come to exist.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    RUN["Resolved BenchmarkRun in the runner child (contract)"]:::store -->|"carries the worker-group topology to"| Q{"More than one worker group, or any worker group under a cross-host launcher? (decision)"}
    Q -->|"no"| INPROC["Execute in-process (stage)"]:::stage
    Q -->|"yes"| CTRL["This runner becomes the controller (stage)"]:::stage

    CTRL -->|"partitions the request budget by worker-group identity and count"| PART["Deterministic work partition (stage)"]:::stage
    PART -->|"hands the partition plan to"| LAUNCH{"Selected launcher (decision)"}
    LAUNCH -->|"local"| SPAWN["Spawns one aiperf --worker-group process per group (stage)"]:::stage
    LAUNCH -->|"slurm"| SRUN["srun / sbatch ranks already exist; rank 0 is the controller (stage)"]:::stage
    LAUNCH -->|"kubernetes"| K8S["Worker-group pods already exist (stage)"]:::stage

    SPAWN -->|"launches"| WG["Worker groups: autonomous issuer and per-group sampler (stage)"]:::stage
    SRUN -->|"ranks become"| WG
    K8S -->|"pods run as"| WG
```

The controller does not execute requests; it partitions, serves the collection
endpoint, merges, and fails the run loudly if any worker group exits non-zero.
Every worker group ships its partition straight to the controller (a flat star).

## 2. Control plane: phaser generations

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
    accTitle: Flowchart for phaser generation control
    accDescr: One monotonic generation counter with replay on attach makes attach ordering irrelevant, and consumers gate on generation-at-least rather than equality so a slept-through generation cannot strand them.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    CTRL["Controller (stage)"]:::stage -->|"increments"| GEN["Monotonic generation counter (store)"]:::store
    GEN -->|"broadcasts with replay on attach"| BCAST["Generation broadcast (stage)"]:::stage
    BCAST -->|"carries"| E1["Synchronized start (event)"]:::src
    BCAST -->|"carries"| E2["Dataset availability (event)"]:::src
    BCAST -->|"carries"| E3["Phase transitions (event)"]:::src
    BCAST -->|"carries"| E4["Completion (event)"]:::src

    LATE["Late-joining worker group (stage)"]:::stage -->|"reads the current generation atomically"| READ["Atomic generation snapshot (store)"]:::store
    READ -->|"then follows live events without missing a transition"| FOLLOW["Replay-to-live follow (stage)"]:::stage
    FOLLOW -->|"gates on generation at or past a threshold, never equality"| GATE["Generation gate (stage)"]:::stage
```

Monotonic plus replay-on-attach is what makes attach ordering irrelevant. Gating
on `>=` rather than `==` is what makes a cyclic progression immune to ABA — a
consumer that slept through a generation still proceeds correctly instead of
waiting forever for an equality that already passed.

## 3. Dataset distribution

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
    accTitle: Flowchart for dataset distribution to worker groups
    accDescr: The controller broadcasts each dataset chunk once with replay on attach, and every worker group indexes only the requests it owns by stable request identity, so ownership is independent of chunk arrival order.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    GEN["Controller chunk generation (stage)"]:::stage -->|"broadcasts each chunk exactly once"| ONCE["Add-only chunk broadcast with replay on attach (stage)"]:::stage
    ONCE -->|"delivers chunks"| WG1["Worker group 1 (stage)"]:::stage
    ONCE -->|"delivers chunks"| WG2["Worker group 2 (stage)"]:::stage
    ONCE -->|"delivers chunks"| WGN["Worker group N (stage)"]:::stage
    ONCE -->|"replays prior chunks"| LATE["Late worker group (stage)"]:::stage

    WG1 -->|"indexes owned requests"| IDX["Owned-request index by stable request identity (store)"]:::store
    WG2 -->|"indexes owned requests"| IDX
    WGN -->|"indexes owned requests"| IDX
    LATE -->|"indexes owned requests"| IDX
```

Indexing by stable `request_id` rather than by arrival position is what makes the
broadcast add-only and order-independent: a worker group that receives chunks in
a different order still owns exactly the same requests.

Controller-to-worker-group dataset and phaser pushes ride the admitted control
plane. In the default token trust mode, post-admission frames carry no
per-frame authentication; the opt-in MAC mode authenticates each closed
purpose — the dataset and phaser subscriptions included — with keyed proofs
and directional replay windows. Neither mode encrypts; transport confidentiality
is out of scope for the control plane.

## 4. Dispatch ordinals: the basis of byte-identical records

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
    accTitle: Flowchart for dense dispatch-ordinal assignment
    accDescr: A single central issuance authority stamps every turn with the absolute slot a one-worker-group run would have used, which is what makes the merged report byte-identical.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    ISSUE["Every issued turn (data)"]:::src -->|"receives a dense dispatch ordinal from"| AUTH["Issuance authority, a single central assignment (stage)"]:::stage
    AUTH -->|"computes"| FORMULA["Ordinal = phase base + m × group count + k, for worker group k's m-th turn of the phase (rule)"]:::stage
    FORMULA -->|"equals"| EQ["The absolute slot a single-worker-group run assigns the same instance (contract)"]:::store

    SHARED["One run-scoped sampler shared across phases (store)"]:::store -->|"enters each phase at the run-global draw base plus the group's shard"| BASE["Dense continuation of the draw frontier (stage)"]:::stage
    BASE -->|"supplies the phase base"| FORMULA

    AUTH -. "never a shared atomic counter" .-> WHY["Shared-atomic self-issue would interleave nondeterministically and break run-to-run float reproducibility (result)"]:::out
```

This is the least obvious and most load-bearing piece. The per-worker-group
sampler is shared across phases (run-scoped), and a
position-addressed shard enters each phase at the run-global draw base plus
its shard id, so the ordinal is a phase base plus an interleaved position —
and that expression is exactly the slot the single-process run would have
used.

A shared atomic counter would be simpler and wrong: the interleaving would vary
run to run, changing floating-point summation order and therefore the report.

## 5. Collection transport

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
    accTitle: Flowchart for the worker-group collection transport
    accDescr: Worker groups reach the controller over one velo messaging plane carrying MessagePack bodies, and artifact files ride the same plane as streamed zstd chunks, so cross-host runs expose no second port.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    WGC["Worker-group transport client: a few control messages plus one final partition, never on the per-request hot path (stage)"]:::stage -->|"sends over"| VELO["velo messaging plane (stage)"]:::stage
    VELO -->|"named handlers decode into one merged channel"| CT["Controller transport (stage)"]:::stage
    CT -->|"hands every worker group's messages"| MERGE["Controller merge (stage)"]:::stage

    ENC["MessagePack bodies as raw velo payloads (contract)"]:::store -->|"round-trips the +inf sketch anchors and NaN metric values that JSON cannot"| VELO

    ART["Per-record artifact files (data)"]:::src -->|"stream as zstd chunks"| ZSTD["Artifact streaming (stage)"]:::stage
    ZSTD -->|"rides the same velo instance and bootstrap, so no second port"| VELO
```

Choosing MessagePack over velo's typed JSON payloads is not a performance
preference: `MetricsHeartbeat` sketches anchor `min = +inf` and records carry NaN
metric values, and JSON round-trips neither. The untagged `MetricValue` encoding
additionally needs a self-describing format.

Artifact shipping has two implementations carrying identical bytes — raw-hyper
HTTP/1 with streaming zstd on a second port, and the velo sibling that reuses the
control plane's existing instance so cross-host deployments need not expose port
9600 at all.

## 6. Three merge contracts, because there are three kinds of result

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
    accTitle: Flowchart for the three distributed merge contracts
    accDescr: Each result kind has its own merge contract — ordered re-ingest for scheduled records, deterministic concatenation for graph records, store append for folded stores — and only the records path claims byte-exact output.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    WG["Worker-group results (data)"]:::src -->|"are dispatched by kind at"| K{"Result kind (decision)"}

    K -->|"scheduled retained records"| A["Records shard partition: raw records plus global dispatch ordinals (data)"]:::src
    K -->|"graph raw records"| B["Graph partition: worker-local order only (data)"]:::src
    K -->|"pre-accumulated folded store"| C["Column-store partition (store)"]:::store

    A -->|"validates the dense ordinal permutation, then re-ingests in global dispatch-ordinal order"| AM["Ordered re-ingest (stage)"]:::stage
    AM -->|"guarantees"| AR["Byte-exact: numeric columns sum in absolute-slot order, ragged columns in append order (result)"]:::out

    B -->|"concatenates by worker-group identity and renumbers dense slots"| BM["Deterministic concatenation (stage)"]:::stage
    BM -->|"guarantees"| BR["Deterministic at a fixed topology; graph record order is inherently local (result)"]:::out

    C -->|"appends stores in worker-group order"| CM["Folded-store append (stage)"]:::stage
    CM -->|"guarantees"| CR["Deterministic at a fixed topology, but row concatenation changes float summation order, so summaries match only to the last ULP (result)"]:::out

    AR -->|"joins"| FINAL["Final controller report: aiperf-v2.json (result)"]:::out
    BR -->|"joins"| FINAL
    CR -->|"joins"| FINAL
```

The records-first path is the authoritative one precisely because it reproduces
single-process summation order. The store path is the cheap live/summary form and
is explicitly *not* claimed to be byte-exact. Presenting them as one generic
"merge" would have hidden that difference behind an average-case-correct API.

Server metrics and network-RTT adjustment cross the boundary with the
partitions: server-metric wire states merge per worker group into the
profiling and warmup summaries, and each merged row is stamped with the
effective RTT of the worker group that issued it, so network-adjusted metrics
adjust each record by its own group's RTT. A worker group whose calibration
produced no RTT is excluded from the network-adjusted metrics with a warning.

## 7. Security boundary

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
    accTitle: Flowchart for the distributed admission security boundary
    accDescr: The transport handshake is only a routing fact; the launcher-delivered private bootstrap and the controller's own join admission establish the run boundary, and the artifact plane authenticates separately over pinned per-run TLS.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    HELLO["velo hello handshake (wire)"]:::src -->|"supplies only"| FACT["An unauthenticated routing fact, never application admission (result)"]:::out

    BOOT["Per-run private bootstrap from the launcher (input)"]:::src -->|"same-host children: a one-shot pipe at an inherited descriptor"| LOCAL["Local worker groups (stage)"]:::stage
    BOOT -->|"kubernetes: one immutable per-run Secret projected to an exact-0600 no-follow file"| K8S["Kubernetes ranks (stage)"]:::stage
    BOOT -->|"slurm: minted once at launch, delivered by environment or an exact-0600 file"| SLURM["SLURM ranks (stage)"]:::stage

    LOCAL -->|"joins"| JOIN["Controller join admission (stage)"]:::stage
    K8S -->|"joins"| JOIN
    SLURM -->|"joins"| JOIN
    JOIN -->|"decodes a bounded request and verifies the run token or MAC proof before installing any state"| BIND["Registration binding: a digest over connection-attributed peers recomputed from the actual connection (store)"]:::store
    BIND -->|"commits transactionally through"| LEDGER["Frozen planned-membership ledger with exact lost-reply retry caching (store)"]:::store
    LEDGER -->|"only then installs"| STATE["Routes, artifact authorization, and session state (stage)"]:::stage
    STATE -->|"dispatches admitted frames by mode at"| MODE{"Negotiated trust mode, never silently downgraded (decision)"}
    MODE -->|"token (default)"| TOK["Raw application frames after one committed admission (stage)"]:::stage
    MODE -->|"mac (opt-in)"| MAC["Keyed per-frame proofs with directional replay windows per closed purpose (stage)"]:::stage

    ART["Cross-host artifact upload (data)"]:::src -->|"authenticates with"| TLS["Pinned per-run TLS plus a registered bearer (stage)"]:::stage
```

What this layer does **not** provide is as important as what it does: it does
not authenticate the velo hello handshake, does not prevent velo peer-table
insertion, and does not encrypt traffic in either trust mode — token mode
carries raw application frames after one committed admission, and MAC mode
authenticates frames without encrypting them. The common worker handoff
carries the run PSK, so an environment-delivered handoff exposes it to
anything that can read that process environment; only the controller's
artifact TLS private key is held back from worker material entirely. The
Kubernetes surface assumes trusted namespace-level
in-cluster access: one immutable per-run Secret carries the bootstrap,
kubelet key projection keeps the controller's TLS private key out of every
worker pod, and endpoint credentials remain independent Secret-backed pod
environment references.

Full record: the cross-host distributed session trust record; residual-risk
ownership and the trust-mode decision live in the velo control-plane redesign
record.

## Code evidence

- CLI role entry points: the CLI's execute-mode `--worker-group` arm and its
  distributed-role module; the flat partition count is
  `DistributedTopologyPlan::resolve` in the engine's distributed controller.
- Controller promotion and responsibilities: the engine's distributed
  controller.
- Deterministic partition and roles: the core crate's distributed model.
- Phaser generations: the engine's distributed phaser.
- Dataset broadcast: the engine's distributed dataset session.
- Dispatch-ordinal assignment: the core crate's distributed issuance model.
- Collection transport and wire encoding: the engine's distributed transport.
- Artifact shipping over velo: the engine's velo artifact shipping.
- Merge contracts: the engine's distributed shard module and the
  controller-side merge dispatch.
- Server-metric and network-RTT merge: the controller's server-metric merge
  and its network-RTT adjustment.
- Admission and session trust: the engine's distributed join, run-bootstrap,
  admitted-session, and join-MAC modules, plus the core crate's protocol
  controller surface.
- Launchers: the CLI's SLURM launcher (native rank dispatch and allocation
  bootstrap; rank 0 alone opens the controller key override) and
  the engine's worker-group launcher. Kubernetes bootstrap
  material is one immutable per-run Secret assembled operator-side by
  the kube crate's operator bootstrap handler and projected by the native
  control plane.
