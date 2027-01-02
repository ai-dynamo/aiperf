---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Eval and Agentic Benchmarking Architecture
---

# Eval and Agentic Benchmarking Architecture

`aiperf eval` is a help-only namespace; user execution uses `eval run` with
configuration or shortcut flags. The diagrams below also show internal library
contracts and programmatic-only conventional sandbox execution;
they are not additional CLI execution modes. This is the subsystem detail behind one node in
section 13 of the
[Native Rust Architecture Atlas](rust-high-level-architecture.md).

Two words describe nearly every type in the `aiperf-eval-*` crates:
*immutable* and *fail-closed*. An evaluation result is a claim about what an
agent did, so the design goal is that no stage can quietly alter the evidence
supporting it — and that anything unrecognized refuses rather than degrades.

## 1. Import: preserve bytes, then normalize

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
    accTitle: Flowchart for eval package import
    accDescr: Local and pinned-Git sources are acquired into an owned canonical snapshot whose source bytes are preserved before strict normalization produces the executable package, an import report, and an immutable trial identity.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    SRC{"Package source (decision)"}
    SRC -->|"local source contract"| DIR["Local task directory or task.toml / task.json (input)"]:::src
    SRC -->|"pinned Git source contract"| GIT["Git package pinned by a full commit object id (input)"]:::src

    DIR -->|"supplies source tree"| ACQ["Source acquisition (stage)"]:::stage
    GIT -->|"supplies source tree"| ACQ
    ACQ -->|"owns"| SNAP["Canonical source-tree snapshot (store)"]:::store
    SNAP -->|"preserved before normalization by"| PRESERVE["Harbor source-byte preservation (stage)"]:::stage
    PRESERVE -->|"normalizes into the executable task package contract"| NORM["Strict native normalization (stage)"]:::stage
    NORM -->|"records source normalization in"| REPORT["Import report (result)"]:::out
    NORM -->|"resolves"| TRIAL["Immutable trial identity (contract)"]:::store
```

Preserving source bytes before normalizing is what makes the import auditable:
the normalized form is what executes, and the preserved bytes are what a reviewer
compares it against. A Git source is pinned to a full commit object id (40- or
64-hex), not a branch or tag, so a re-run resolves the same tree.

## 2. Canonical execution and retained conventional sandboxes

ToolLoop and external-agent runs use the canonical task/trial lifecycle. Harbor
lock suites use `aiperf eval run` (`dataset.kind: harbor`); Open LAB live tasks
use the separately admitted ToolLoop route. Conventional Docker/local sandbox
library calls are retained independently of those public authoring routes.

General graph/profile execution is separate.

## 3. Ordering: import, sandbox, verifier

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
    accTitle: Flowchart for eval coordination ordering
    accDescr: The evaluation coordinator orders import, then sandbox preparation, then verifier preparation; fail-closed capability preflight and an immutable recipe gate sandbox preparation.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    C["Evaluation coordinator (stage)"]:::stage -->|"orders"| O1["1. Import (stage)"]:::stage
    O1 -->|"then"| O2["2. Sandbox preparation (stage)"]:::stage
    O2 -->|"then"| O3["3. Verifier preparation (stage)"]:::stage
    O3 -->|"then"| EXEC["Execution (result)"]:::out

    PRE["Agent capability contracts (input)"]:::src -->|"checked by"| FC["Fail-closed sandbox preflight (stage)"]:::stage
    FC -->|"gates"| O2

    IMG["Pinned sandbox image identity (store)"]:::store -->|"pinned in"| RECIPE["Sandbox recipe: pins image and workspace selection (contract)"]:::store
    RECIPE -->|"configures"| O2
```

Preflight is fail-closed on agent capability: a package that declares a
capability the sandbox cannot provide refuses before anything runs, rather than
producing a low score that looks like a model failure.

## 4. Verifier isolation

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
    accTitle: Flowchart for verifier isolation
    accDescr: A separate verifier receives only explicitly declared artifacts through a bounded transfer; reward.json takes precedence in deterministic reward parsing, and regrades append to an immutable versioned score.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    MODE{"Verifier topology contract (decision)"}
    MODE -->|"shared"| SH["Verifier shares the agent sandbox (stage)"]:::stage
    MODE -->|"separate"| ISO["Verifier receives a fresh root (stage)"]:::stage

    ISO -->|"requires"| DECL["Exact artifact declarations for the isolated handoff (contract)"]:::store
    DECL -->|"bounds"| COLLECT["Collection and transfer of explicitly declared artifacts only (stage)"]:::stage
    COLLECT -->|"materializes the handoff in"| MAT["Declared-artifact materialization in the verifier sandbox (stage)"]:::stage
    SH -->|"verifier runs in place"| RUN["Verifier run (stage)"]:::stage
    MAT -->|"enables"| RUN
    RUN -->|"scored by"| REWARD["Deterministic reward parsing: reward.json takes precedence (stage)"]:::stage
    REWARD -->|"produces"| SCORE["Immutable versioned score over preserved trial evidence (store)"]:::store
    SCORE -->|"extended only by"| REGRADE["Append-only regrades that never mutate the original result (result)"]:::out
```

Isolation is about trust, not tidiness: a verifier sharing the agent's sandbox
can be influenced by anything the agent left behind. The `separate` mode transfers
only explicitly declared artifacts, so what the verifier sees is a stated
contract rather than whatever happened to be on disk.

Scores are versioned and immutable, and a regrade appends rather than
overwrites — so the record of what was originally concluded survives.

## 5. Multi-step tasks and Compose sidecars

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
    accTitle: Flowchart for multi-step tasks and Compose sidecars
    accDescr: Explicit benchmark steps sequence backend-neutral execution over leased task environments; task-authored Compose sidecars run under a strict policy with a bounded lifecycle, and workspace overlays apply candidate patches atomically.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    MS["Explicit benchmark steps (input)"]:::src -->|"sequenced by"| SEQ["Backend-neutral execution sequencing (stage)"]:::stage
    SEQ -->|"holds"| LEASE["Backend-neutral leases for task-owned benchmark environments (store)"]:::store

    COMP["Task-authored Compose sidecars (input)"]:::src -->|"admitted by"| POL["Strict Compose policy (stage)"]:::stage
    POL -->|"generates"| MAIN["Generated main service under AIPerf control (stage)"]:::stage
    POL -->|"bounds"| LIFE["State-bounded Compose project lifecycle (stage)"]:::stage
    LIFE -->|"ends in"| TEARDOWN["Bounded teardown (result)"]:::out

    WS["Workspace (store)"]:::store -->|"branched into"| OVER["Immutable branch overlays (store)"]:::store
    OVER -->|"receive"| PATCH["Atomically applied candidate patches (stage)"]:::stage
```

Compose overlays let a task bring its own dependencies (a database, a mock
service) while the policy keeps the generated `main` service under AIPerf's
control. The project lifecycle is state-bounded so a failed run cannot leave
containers behind indefinitely.

Workspace overlays are immutable branches with atomically applied candidate
patches, which is what makes a multi-trial task's state transitions auditable.

## 6. Evidence and results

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
    accTitle: Flowchart for eval evidence and results
    accDescr: One trial accumulates append-only evidence into sealed completion facts and orthogonal immutable outcome facts, joined by health verdicts.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    ATT["Evaluation trial (input)"]:::src -->|"recorded as"| EV["Append-only immutable evidence identities (store)"]:::store
    EV -->|"listed in"| MAN["Canonical artifact manifests retained by the trial bundle (store)"]:::store
    MAN -->|"sealed into"| SEAL["Sealed completion facts over frozen Harbor evidence (store)"]:::store
    SEAL -->|"resolved into"| RES["Orthogonal immutable outcome facts for one trial (result)"]:::out

    HEALTH["Task health and quarantine verdicts (store)"]:::store -->|"join"| RES
```

"Orthogonal" outcome facts means the result does not collapse distinct
conditions into one status — a task that was quarantined, one whose agent failed,
and one whose verifier scored zero are different facts, not three spellings of
"failed".

## 7. Shared registries, without an eval-local graph factory

Endpoint, transport, tokenizer, graph, clock, observer and exporter selection
remain with their existing owners; eval has no local graph factory or
lowering seam. External-agent terminal supervision and bounded capture facts
are independent of graph lowering.

## Code evidence

- Help-only namespace and leaf registry: the `aiperf` crate's eval module.
- Public configuration/shortcut execution: the `aiperf` crate's eval run module.
- Canonical execution lives in the `eval` crate's trial-run module and the
  shared task runtime.
- Import and normalization: the `eval` crate's source-import modules (entry
  point, Harbor importer, normalization, source snapshots) and its core import
  report.
- Coordination order and preflight: the `eval` crate's execution coordinator and
  its agent execution contracts.
- Sandbox recipes and backends: the `eval` crate's execution recipe contracts,
  its Docker process module, its docker-runtime contracts (command contracts and
  provider traits; `docker_runtime.rs` retains their namespace root), its
  local-process backend, and its wire plan model.
- Verifier isolation and reward: the `eval` crate's verifier contracts, its wire
  verifier execution, artifacts and reward models, and its regrade contract.
- Multi-step, Compose, and workspace overlays: the `eval` crate's multi-step
  execution, task environment, Compose policy and project, workspace execution
  contract, and execution artifacts.
- Retained shared graph protocol and capture vocabulary: the `eval` crate's
  adapter-protocol and capture-evidence contracts and the `workloads` crate's
  native graph plan.
- Evidence, scores, and health: the `eval` crate's evidence contract and its
  core artifact-manifest, score, health and trial models.
