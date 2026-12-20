---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Dataset Pipeline Architecture
---

# Dataset Pipeline Architecture

The `dataset` module of `aiperf-workloads` owns one linear pipeline: `load -> compose -> store -> sample
-> materialize`. Every execution mode that sends a request built from authored
or synthetic content walks it. This page is the subsystem detail behind section
4 of the [Native Rust Architecture Atlas](rust-high-level-architecture.md).
Each figure names elements by architectural role; the code symbols behind them
are in the prose and in the [Code evidence](#code-evidence) section, never in
the figure.

The invariant that shapes the whole crate: text, preformatted messages, raw
bodies, tools, headers, and multimodal payloads are interned exactly once into
a content-addressed, parentless packed arena, and `Conversation`/`Turn` hold
only dense handles. Prompt and transcript prefix ordering lives in the program
layer above the arena, not in the content identity itself. Sharing a `Dataset`
across worker threads therefore shares the payload bytes, not copies of them.

## 1. Which pipeline a run enters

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
    accTitle: Flowchart for dataset pipeline entry
    accDescr: Synthetic, file, and public dataset specs differ only in source construction and compose-time policy; all three converge on one registry-owned build that freezes one dataset type.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    SPEC["Resolved Config-v2 dataset spec (input)"]:::src -->|"spec kind selects builder"| KIND{"Dataset spec kind? (decision)"}
    KIND -->|"synthetic"| SYN["Synthetic build: inline sentinel source (stage)"]:::stage
    KIND -->|"file"| FILE["File build: path or inline records (stage)"]:::stage
    KIND -->|"public"| PUB["Public build: URL or Hugging Face dataset (stage)"]:::stage

    SYN -->|"authors source and compose policies"| BUILD["Registry-owned dataset build (stage)"]:::stage
    FILE -->|"authors source and compose policies"| BUILD
    PUB -->|"authors source and compose policies"| BUILD
    TOK["Tokenizer: tiktoken · Hugging Face · server-side (input)"]:::src -->|"tokenizes during composition"| BUILD
    BUILD -->|"freezes"| DATASET["Frozen dataset: conversations plus segment store (store)"]:::store
```

The three builders differ only in how they produce a `DatasetSource` and which
compose-time policies they set. Synthetic generation is not a separate pipeline:
it is an inline sentinel source (`{"__aiperf_synthetic": true}`, with a
`__aiperf_synthetic_rankings` variant) handled by a registered loader, so
synthetic and authored data converge on the same `build_dataset` call and the
same frozen output type.

Policies bound at this stage and never re-decided later include the verbatim
system prompt, raw-token-id requirements, the endpoint's token context policy
(which selects the conversation context mode), leading-system-message hoisting,
output-length distribution, media prefetch, and trace synthesis.

## 2. Format selection: explicit name or structural probe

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
    accTitle: Flowchart for dataset format selection
    accDescr: An explicit format name selects a registration directly; otherwise a structural probe must be claimed by exactly one registered loader, or detection fails closed.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    SRC["Dataset source: path · inline · bytes · URL · Hugging Face (input)"]:::src -->|"checks for explicit format name"| EXPL{"Explicit format name? (decision)"}
    EXPL -->|"yes"| GET["Lookup by normalized, dash/underscore-insensitive name (stage)"]:::stage
    EXPL -->|"no"| PROBE["Probe the first record or path without consuming the source (stage)"]:::stage
    PROBE -->|"supplies probe value"| DETECT["Detection: every registered loader claims or declines the probe (stage)"]:::stage
    GET -->|"selects"| REG["Format registration: paired loader and composer (store)"]:::store
    DETECT -->|"exactly one claimant"| REG
    DETECT -->|"zero claimants"| E1["Fail: loader not found (result)"]:::out
    DETECT -->|"two or more claimants"| E2["Fail: ambiguous loaders, every claimant named (result)"]:::out
```

The probe shape depends on the source kind:

- A directory probes as its path only.
- `parquet`/`arrow`/`ipc` files probe as their path only; a non-JSON first row
  (for example a CSV header) also degrades to a path-only probe.
- A `.json` document probes as its whole value, with an array contributing its
  first element; line-wise JSON in a `.json` file stays a first-line probe.
- `jsonl`, in-memory bytes, and inline values probe as the first non-empty
  JSON line or value.
- A URL or Hugging Face id produces an empty probe; the loader claims it by
  source kind alone.

Detection is fail-closed in both directions. A record carrying an explicit
`type` field is matched against the registered names first, and a mismatch
fails closed rather than falling through to structural detection. Otherwise
exactly one loader must claim the probe: zero is `LoaderNotFound`, more than
one is `AmbiguousLoader` naming every claimant. There is no priority ordering
that silently picks a winner, so adding a loader whose `can_load` is too
permissive breaks detection loudly instead of changing which format an
existing run resolves to.

A loader and its composer are registered as one pair. That pairing is the
reason format-specific parsing never leaks into composition: the loader
produces `RawRow`s and nothing else, and only its own composer knows how to
turn those rows into conversations.

## 3. The linear pipeline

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
    accTitle: Flowchart for the linear dataset pipeline
    accDescr: The format loader parses rows, its paired composer turns them into handle-carrying conversations, and content-addressed interning plus one freeze seals the shared segment store.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    subgraph Load["load (pipeline stage)"]
        LOADER["Format loader: parse or fetch (stage)"]:::stage -->|"emits"| ROWS["Raw rows: value · wire bytes · session · grouping · origin (data)"]:::src
        ROWS -->|"truncated at the row cap by"| TRUNC["Row-cap truncation; session-planned formats exempt (stage)"]:::stage
    end
    subgraph Compose["compose (pipeline stage)"]
        COMP["Paired composer with tokenizer, segment builder, and session-id generator (stage)"]:::stage -->|"produces"| CONV["Conversations holding dense handles (data)"]:::src
        CONV -->|"receive common contexts from"| CTX["Common contexts: system prompt, shared prefixes, context rebasing (stage)"]:::stage
    end
    subgraph Store["store (pipeline stage)"]
        INTERN["Content-addressed interning, BLAKE3 identity (store)"]:::store -->|"sealed by"| FREEZE["One freeze into the layered store (store)"]:::store
    end
    TRUNC -->|"feeds rows"| COMP
    CTX -->|"interns payloads"| INTERN
    FREEZE -->|"assembled with sampling strategy and context mode"| ASSEMBLE["Frozen dataset (store)"]:::store
```

`LoadConfig::sampling_strategy` wins when authored; otherwise the loader's own
`preferred_sampling_strategy` applies (default `shuffle`). Runtime dataset
builds always author it (config default `sequential`), so the loader preference
is only reached by internal callers that leave it unset. The same fallback
shape governs context mode: `DatasetLoader::default_context_mode` is a
format-implied override, `ComposeConfig::default_context_mode` is the
fallback, and an authored context mode outranks both. A format whose semantics
require a specific context behavior states it once on the loader rather than
at every call site. Session-planned loaders own their selection from a
manifest, so the row cap is never applied to them: a trailing truncation could
cut a session mid-trajectory.

### Windowed ingestion for bounded memory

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
    accTitle: Flowchart for windowed dataset ingestion
    accDescr: Bounded windows load, compose, and seal one store layer each against one shared builder; the store freezes once when a window returns empty or the row cap is reached.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    W0["Load next window from the loader cursor (stage)"]:::stage -->|"checks batch against row cap"| EMPTY{"Batch empty or row cap reached? (decision)"}
    EMPTY -->|"yes"| FR["Freeze once into the layered store (store)"]:::store
    EMPTY -->|"no"| C0["Compose batch and apply common contexts (stage)"]:::stage
    C0 -->|"seals one layer"| L0["New store layer (store)"]:::store
    L0 -->|"advances to the next window"| W0
```

When `LoadConfig::window_size` is set, ingestion runs batch-by-batch against a
cursor the loader owns through interior mutability, so the default trait body
still works through `Arc<dyn DatasetLoader>`. Each batch composes into the same
`LayeredSegmentBuilder` and closes a layer. Session ids stay durable across
windows because the `SessionIdGenerator` counter persists for the whole build,
not per batch — otherwise two windows would mint colliding ids.

## 4. Sampling and per-session state at run time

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
    accTitle: Flowchart for run-time sampling and per-session state
    accDescr: One shared frozen dataset feeds a partitioned or direct sampler behind a thread-local shared cell, and the conversation-source seam exposes three draw paths that all yield walking session state.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    DS["Shared frozen dataset, one per worker thread (store)"]:::store -->|"sampled through"| SREG["Sampler strategy: random · sequential · shuffle (stage)"]:::stage
    SREG -->|"partitions when distributed"| PART{"Distributed run? (decision)"}
    PART -->|"yes"| PS["Worker-group-partitioned sampler (stage)"]:::stage
    PART -->|"no"| RAW["Direct sampler (stage)"]:::stage
    PS -->|"shared behind"| SHARED["Thread-local shared sampler cell (store)"]:::store
    RAW -->|"shared behind"| SHARED

    SHARED -->|"draws through"| SRC["Conversation source seam (stage)"]:::stage
    SRC -->|"ordinary draw by correlation id"| N1["Sampler-driven draw (stage)"]:::stage
    SRC -->|"draws absolute corpus position"| N2["Position-addressed draw (stage)"]:::stage
    SRC -->|"replays one authored conversation exactly once"| N3["Fixed-schedule replay draw (stage)"]:::stage
    N1 -->|"yields"| SESSION["Runtime session with conversation walking state (store)"]:::store
    N2 -->|"yields"| SESSION
    N3 -->|"yields"| SESSION
```

`ConversationSource` is the seam every timing workload draws through, so no
workload branches on a concrete loader kind. Three draw paths exist because
three callers own different things:

- `next` is the ordinary sampler draw, and the source owns the cursor.
- `next_at_position` exists for callers that own a globally ordered position
  sequence — the whole-corpus source of controller-owned routing draws by
  absolute corpus position.
  Callers must first probe `is_position_addressed`, because the default
  implementation silently degrades to `next`, and a source with its own cursor
  would otherwise be double-advanced.
- `session_for` bypasses sampling entirely so fixed-schedule replay sends every
  authored trace entry exactly once.

`sampled_conversations` is deliberately distinct from `conversations`: work
enumeration (fixed-schedule replay, single-turn-per-conversation, per-worker-group
`inputs.json`) reads what the source enumerates, while distribution-shaped setup
math reads what it can actually draw. They diverge whenever a source addresses
absolute corpus positions outside its own partition.

## 5. Materialization into a wire request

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
    accTitle: Flowchart for materialization into a wire request
    accDescr: Preparation compiles reusable request programs and image counts once; each turn materializes wire bytes from the session walking state, the prepared endpoint, and the frozen store, and a captured reply splices into the next turn.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    SETUP["Preparation: compile static envelopes and request programs (stage)"]:::stage -->|"caches"| PLANS["Prepared plans and image counts per endpoint (store)"]:::store
    SESS["Conversation session walking state (store)"]:::store -->|"advances or seeks to turn index"| MAT["Prepared request materialization (stage)"]:::stage
    PLANS -->|"supplies byte-identical plan"| MAT
    EP["Worker-local prepared endpoint (stage)"]:::stage -->|"formats through"| MAT
    ARENA["Frozen segment store (store)"]:::store -->|"resolves handles to bytes"| MAT
    MAT -->|"produces"| REQ["Wire request (result)"]:::out

    REPLY["Terminal response (input)"]:::src -->|"folded into the session by"| CAP["Reply capture (stage)"]:::stage
    CAP -->|"splices reply into the next turn's growing prompt"| SESS
```

Three `RequestMaterializer` implementations exist: `EndpointRequestMaterializer`
for the ordinary dialect path, `WsRequestMaterializer` for WebSocket endpoints,
and `TraceHashAwareRequestMaterializer` for trace formats that must forward
recorded hash ids as KV hints. All three resolve through the same
prepared-endpoint and segment-arena inputs.

Body plans are compiled at preparation for the eligible static cases
(`Dataset::lower_programs` and its static-envelope and request-program passes),
so dispatch reuses byte-identical plans rather than re-planning per request.
Image counts are computed with the plan (`PreparedEndpoint::prepared_image_count`)
and carried on the materialized request for the same reason: recovering one
number by deserializing the body that was just assembled is the kind of
hot-path cost this seam exists to avoid.

Multi-turn continuation is a walking state, not a re-draw. `capture_response`
folds the model reply into the session, and the next turn materializes with that
reply spliced into its prompt — which is exactly why `centralized` dispatch can
only defer materialization to the worker for single-turn credits.

## 6. Where trace synthesis and media prefetch bind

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
    accTitle: Flowchart for trace synthesis and media prefetch binding
    accDescr: Trace synthesis reshapes only the four recorded-trace formats, is caps-only for baseten_trace, and is refused everywhere else; media prefetch resolves remote image URLs before any credit is issued.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    SYNTH["Authored trace synthesis block (input)"]:::src -->|"gates synthesis by format"| FMTQ{"Dataset format? (decision)"}
    FMTQ -->|"mooncake_trace · bailian_trace · burst_gpt_trace · h_cua_perf"| FULL["Full reshaping: speedup, prefix/prompt/output multipliers, length caps, block size (stage)"]:::stage
    FMTQ -->|"baseten_trace"| CAPS["Length caps only; reshaping refused (stage)"]:::stage
    FMTQ -->|"any other format"| REFUSE["Refused before load (result)"]:::out

    PREFETCH["Authored media prefetch (input)"]:::src -->|"fetches remote image URLs before any credit is issued"| RESOLVER["Prefetch media resolver (stage)"]:::stage
```

`baseten_trace` replays recorded prompts verbatim and forwards recorded
`hash_ids` as KV hints, so hash-reshaping synthesis would change nothing on the
wire while desyncing those hints. The build refuses the reshaping fields there
and accepts only the length caps. Full reshaping is accepted only for
`mooncake_trace`, `bailian_trace`, `burst_gpt_trace`, and `h_cua_perf`; every
other format is refused outright rather than silently ignoring the synthesis
block.

Media prefetch is a compose-time resolver choice for the same reason: fetching a
remote image URL during dispatch would put network latency inside the measured
request.

## Code evidence

- Pipeline contract and interning invariant: the workloads crate's dataset
  contract and loader contract modules, plus the core crate's layered segment
  store and segment program types.
- Source, load config, and raw row: the workloads crate's dataset loader module.
- Loader/composer seams: the workloads crate's dataset loader module and its
  dataset-loader compose module.
- Registration set and fail-closed detection: the workloads crate's
  dataset-loader registry.
- Linear build, windowed build, and assembly: the same registry's build and
  assembly passes.
- Segment arena freeze and layering: the core crate's layered segment store and
  its segment arena types.
- Spec-to-pipeline builders and synthesis gating: the engine's execute-phase
  dataset build step.
- Sampling and partitioning: the workloads crate's dataset sampler.
- Draw seam and position addressing: the workloads crate's multiturn module and
  the core crate's dispatch turn step.
- Setup precomputation and session walking: the workloads crate's runtime
  dataset and request materialization modules.
- Trace synthesis policy and media prefetch: the workloads crate's synthesis
  policy, dataset input, and media prefetch modules.
