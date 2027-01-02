---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Determinism and Reproducibility
---

# Determinism and Reproducibility

This document answers one question that no other page answers in full: **given
the same inputs, what reproduces, and what does not?**

The material is cross-cutting by nature — pieces live in the RNG crate, the
dataset pipeline, the scheduler, the distributed merge, and the metrics fold.
Collected here so a developer can reason about a reproducibility claim without
reassembling it from six subsystems.

Each figure names elements by architectural role; the code symbols and file
paths behind them are in the prose and in the [Code evidence](#code-evidence)
section, never in the figure.

## 1. The seed algebra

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
    accTitle: Flowchart for the run seed algebra
    accDescr: Every stream depends only on the root seed and its identifier, so creating or drawing any other child cannot perturb it.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    ROOT["Run root seed, optional (input)"]:::src -->|"checked once"| Q{"Seeded? (decision)"}
    Q -->|"seed present"| DER["Derive one named child stream (stage)"]:::stage
    Q -->|"seed absent"| ENT["Fresh entropy-seeded generator (input)"]:::src

    DER -->|"hashes the root seed and identifier, and nothing else"| HASH["Child seed = f(root seed, identifier) (contract)"]:::store
    HASH -->|"seeds"| NATIVE["Native backend: BLAKE3 first 8 digest bytes as a big-endian seed into Pcg64 (stage)"]:::stage
    HASH -->|"seeds"| PY["Python-compatible backend: SHA-256 into a CPython Mersenne Twister plus a numpy-compatible PCG64 (stage)"]:::stage

    HASH -->|"guarantees"| INV["Creating or drawing from any other child cannot perturb this stream (result)"]:::out
```

This is the property everything else rests on: a stream depends only on
`(root_seed, identifier)`, **never on creation order or draw order**. Adding a
new component that derives its own stream therefore cannot shift an existing
component's output, and reordering initialization cannot either.

The identifier strings themselves are part of the reproducibility contract.
Changing one reseeds that component for every deterministic run, which is why
they are centralized as named constants rather than written inline at each call
site.

## 2. Named streams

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
    accTitle: Flowchart for the canonical stream namespace
    accDescr: Dotted stream names are part of the reproducibility contract; each consumer derives its stream once during construction.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    NS["Canonical stream namespace: dotted names (contract)"]:::store -->|"names"| C["composer.*: conversation.turn_count · conversation.turn_delay · turn.max_tokens · turn.model_selection (data)"]:::src
    NS -->|"names"| D["dataset.*: prompt.corpus/length/prefix · image.* · audio.* · video.* · coding_content.* · rankings.* · loader.* · sampler.* · synthesis.* (data)"]:::src
    NS -->|"names"| G["graph.*: arrival · phase · node.cancellation · node.cancellation.worker (data)"]:::src
    NS -->|"names"| M["models.sequence.distribution (data)"]:::src
    NS -->|"names"| S["streaming.synthesis.*: prefix · record · shard (data)"]:::src
    NS -->|"names"| MO["mock.dcgm · mock.errors (data)"]:::src
    NS -->|"names"| T["timing.*: ramp.poisson · request.cancellation · request.cancellation.worker · request.gamma_interval · request.poisson_interval · request_rate (data)"]:::src```

New consumers add a distinct dotted name and derive **once during
construction** — not per draw, and not lazily on first use, either of which
would reintroduce an order dependency through the back door.

## 3. Backend selection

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
    accTitle: Flowchart for RNG backend selection
    accDescr: The Python-compatible backend is the default so seeded runs reproduce Python AIPerf byte-for-byte; the native backend is an explicit opt-in whose streams differ.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    ENV["AIPERF_RNG_BACKEND (input)"]:::src -->|"selects"| B{"Backend value (decision)"}
    B -->|"rust"| RUST["Native backend: BLAKE3 + Pcg64 (stage)"]:::stage
    B -->|"unset or python (default)"| COMPAT["Python-compatible backend: SHA-256 + CPython Mersenne Twister + numpy-compatible PCG64 (stage)"]:::stage
    B -. "unrecognized value warns and falls back" .-> COMPAT
    RUST -->|"wraps as"| WRAP["One backend-agnostic runtime generator type (stage)"]:::stage
    COMPAT -->|"wraps as"| WRAP
```

The Python-compatible backend is the default so a seeded run reproduces the
Python implementation byte-for-byte. The native BLAKE3 + Pcg64 backend is an
explicit `AIPERF_RNG_BACKEND=rust` opt-in; its seeded streams differ from the
Python implementation. An unrecognized value logs a warning and falls back to
the default rather than failing.

## 4. Order independence under parallelism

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
    accTitle: Flowchart for order independence under parallelism
    accDescr: Hash-scoped reseeding makes generated content a pure function of trace and hash id; central ordinal assignment keeps issuance order-independent without a shared atomic.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    subgraph HashScoped["Parallel trace synthesis"]
        HID["Hash-scoped generator (stage)"]:::stage -->|"deterministically reseeds the inner stream per"| PAIR["Each (trace id, hash id) pair (stage)"]:::stage
        PAIR -->|"makes generated content independent of"| WS["Worker scheduling (result)"]:::out
        HID -->|"preserves without consuming state"| BASE["A base seed; seed 0 is legal (contract)"]:::store
    end

    subgraph Dispatch["Distributed issuance"]
        ORD["Ordinal = phase base + m × group count + group index (contract)"]:::store -->|"equals"| EQ["The single-process absolute slot (result)"]:::out
        ORD -. "replaces" .-> NOTATOMIC["Shared-atomic self-issue, which interleaves nondeterministically and breaks run-to-run float reproducibility (rejected)"]:::out
    end

    subgraph Phases["Cross-phase sampler continuity"]
        SHARED["One position-addressed sampler shared across phases, run-scoped (store)"]:::store -->|"enters each phase at"| POS["Its global draw base (stage)"]:::stage
        POS -->|"which is why the ordinal carries"| BASE2["A phase base (result)"]:::out
    end
```

Two separate mechanisms defend order independence at different layers. Within
content generation, hash-scoped reseeding makes output a pure function of
`(trace_id, hash_id)`, so worker scheduling is irrelevant. Within issuance, a
single central ordinal assignment replaces what would otherwise be a shared
atomic — and a shared atomic is not merely slower, it changes floating-point
summation order and therefore the report.

## 5. What the clock guarantees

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
    accTitle: Flowchart for the clock guarantee
    accDescr: One UTC/monotonic anchor per run keeps every derived UTC value monotonic even across a wall-clock step; the virtual clock makes event ordering deterministic.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    CLOCK["Clock seam: now + sleep (stage)"]:::stage -->|"drives"| REAL["Real clock: wall time; run-to-run timing varies (stage)"]:::stage
    CLOCK -->|"drives"| SIM["Virtual clock: integer-nanosecond virtual time with deterministic event ordering (stage)"]:::stage

    UTC["Anchor capture, once per run incarnation (stage)"]:::stage -->|"produces"| ONE["One UTC/monotonic anchor per run (store)"]:::store
    ONE -->|"pairs"| PAIR["A monotonic instant with the UTC instant it represents, plus the read bracket's half-width (store)"]:::store
    PAIR -->|"derives every UTC-labelled value through"| DERIVE["Anchored UTC derivation (stage)"]:::stage
    DERIVE -->|"so"| NEVER["A wall-clock step never reorders derived UTC (result)"]:::out
```

`RealClock` overrides `capture_utc_anchor` by selecting the first tightest of 32
`SystemTime` reads bracketed between two monotonic reads, pairing the selected
wall instant with its bracket midpoint, and refusing an authored epoch. The
defaulted trait body serves virtual clocks with an authored epoch and
zero uncertainty, and refuses any other clock. One anchor per run is what makes
derived UTC monotonic even across an NTP step.

Measurement and firing gates must not call `Instant::now`, `SystemTime::now`,
or Tokio timers directly; all scheduling and measurement time flows through the
clock seam. Under `SimClock` the run is fully deterministic including event
ordering, which is what the dry-run harness and the transports' in-memory
carriers exploit.

## 6. What reproduces, and what does not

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
    accTitle: Flowchart for what reproduces and what does not
    accDescr: Exact-fold content and reports reproduce across any topology; sketch and folded summaries are deterministic only at a fixed topology; wall-clock latency and torch acquisition do not reproduce.
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    subgraph Yes["Reproduces exactly"]
        Y1["Dataset content, sampling, and synthesis at a fixed seed (result)"]:::out
        Y2["Exact-fold report across ANY worker count and ANY worker-group count (result)"]:::out
        Y3["Graph record concatenation at fixed topology (result)"]:::out
        Y4["Virtual-clock event ordering (result)"]:::out
        Y5["Sweep axis order, directory names, per-variation seeds (result)"]:::out
        Y6["Seeded TPE search suggestions (result)"]:::out
    end

    subgraph Approx["Deterministic only at fixed topology"]
        A1["Sketch percentiles / stddev: digest re-clustering depends on merged weights (result)"]:::out
        A2["Folded column-store summaries: row concatenation changes float summation order, matching only to the last ULP (result)"]:::out
    end

    subgraph No["Does not reproduce"]
        N1["Wall-clock latency values under the real clock (result)"]:::out
        N2["Torch (BoTorch) acquisition across processes (result)"]:::out
        N3["Server metrics and network-RTT-adjusted metrics in the distributed final report (result)"]:::out
    end
```

The distinction between the first two boxes is the one most often gotten wrong.
The **exact** path is byte-identical across topologies because retained records
are re-ingested in global dispatch-ordinal order, reproducing single-process
summation order. The **sketch** path is deterministic at a fixed topology but
not across topologies: the worst measured spread at default compression 500 is
`7.3435e-3` at p50, and the declared bound `fold::DIGEST_QUANTILE_REL_EPSILON`
(`1e-1`) retains headroom over every named measurement, including the
earlier compression-100 measurement of `5.6e-2` at p50. Runs that need
order-independent percentiles use the exact path, which is the default.

A related hazard is currently **unguarded**: sketch retention discards the
per-record concurrency curve that `--steady-state` window detection reads, but
the combination is applied with no conflict check.

## 7. Reproducing a run in practice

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
    accTitle: Flowchart for reproducing a run in practice
    accDescr: Six pinning steps reproduce content and report structure; latency comparison additionally requires fixed topology, hardware, and server state.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    P1["Pin random_seed (step)"]:::stage -->|"then pin"| P2["The tokenizer id and revision (step)"]:::stage
    P2 -->|"then pin"| P3["The dataset revision or input file (step)"]:::stage
    P3 -->|"then keep"| P4["The default exact fold (no --sketch-metrics) (step)"]:::stage
    P4 -->|"then keep"| P5["AIPERF_RNG_BACKEND unset (python default) on both sides (step)"]:::stage
    P5 -->|"gives"| P6["Identical content under freely varying worker and worker-group counts (result)"]:::out
    P6 -->|"but latency comparison also holds fixed"| P7["Topology, hardware, and server state (result)"]:::out
```

Steps 1–6 give reproducible *content and report structure*. Step 7 is a separate
claim: measured latency is a property of the system under test, and no amount of
client-side determinism makes a real server respond identically twice.

## Code evidence

- Seed algebra and backends: the core RNG module and its derive submodule.
- Stream namespaces: the core RNG namespace module.
- Backend selection: the core RNG configured-backend module.
- Hash-scoped parallel synthesis: the core RNG hash-id module.
- Clock and UTC anchor: the core clock and its real-clock implementation.
- Dense dispatch ordinals and the run-global draw frontier that continues a
  position-addressed sampler across phase boundaries: the core distributed
  issuance module.
- Merge determinism classes: the engine distributed shard module.
- Fold tolerances: the results metrics fold module.
- Steady-state/sketch combination (currently unchecked): the workloads
  canonical-plan resolve options.
- Sweep seeds and ordering: the aiperf profile module.
- Search seeding and the torch-acquisition caveat: the core planner protocol,
  the planner shim, and the BoTorch planner.
