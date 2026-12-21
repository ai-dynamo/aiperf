---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: CLI Process and Command Surface
---

# CLI Process and Command Surface

`aiperf` (package `aiperf`, binary `aiperf`, library target `aiperf\_cli`) is the
native public CLI and engine
host. It owns Config v2 resolution, profile execution, sweeps, distributed
roles, metrics/exporters, and the public Kubernetes command surface. The
in-cluster reconciler is the native operator. `analyze` and
`plot` are the only public Python utility delegations.

This document expands the product-surface diagram of the
[Native Rust Architecture Atlas](rust-high-level-architecture.md) into the full
routing, process, and auxiliary-command picture.

One fact governs the whole file layout: **there is no separate execution
binary.** The entry point re-execs itself as `aiperf --execute-v2` for a
profile run, so the binary to launch is just `current_exe()`.

Each figure names elements by architectural role; the code symbols and file
paths behind them are in the prose and in the [Code evidence](#code-evidence)
section, never in the figure.

## 1. Routing, with internal modes intercepted first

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
    accTitle: Flowchart for command routing with internal modes intercepted first
    accDescr: Private role flags and execution-mode flags are intercepted before public parsing, so their stdio protocols and hidden roles never appear in the public command surface; unknown commands are refused before any subprocess starts.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    ARGV["aiperf argv (input)"]:::src -->|"classifies"| PRE{"Intercepted internal flag? (decision)"}
    PRE -->|"--kube-* role flags"| KROLE["Private in-cluster Kubernetes roles (stage)"]:::stage
    PRE -->|"--execute-v2 / --validate-v2"| EXEC["Direct runner mode over protocol-v2 stdio (stage)"]:::stage
    PRE -->|"--worker-group"| WG["Distributed worker-group role (stage)"]:::stage
    PRE -->|"--capabilities"| CATALOG["Print the linked catalog as JSON (result)"]:::out
    PRE -->|"public or hidden command"| ROUTER["Native command router (stage)"]:::stage
    ROUTER -->|"runs"| BENCH["Benchmark and cluster commands: profile · config · cache · kube · slurm (stage)"]:::stage
    ROUTER -->|"runs"| LOCAL["Local inspection commands: graph · eval · playback · compare · chat · validate · analyze-trace · synthesize · metrics · plugins (stage)"]:::stage
    ROUTER -->|"runs"| ROLES["Hidden distributed roles: controller · worker-group (stage)"]:::stage
    ROUTER -->|"delegates to Python"| UTILITY["Python utility allowlist: analyze · plot (result)"]:::out
    ROUTER -->|"refuses before any subprocess starts"| UNK["Unknown commands (result)"]:::out
```

Intercepting the internal modes before public parsing runs is what keeps a
hidden stdio protocol from appearing in `--help`, and keeps a public flag
rename from accidentally changing the internal contract. The private
`--kube-*` in-cluster role flags dispatch before even those modes, so an
in-cluster role process never touches the public command surface.

## 2. Parent and child responsibilities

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
    accTitle: Flowchart for parent and runner-child responsibilities
    accDescr: The parent plans, validates control hooks, owns logging and signal forwarding, and renders the terminal response; the runner child decodes, validates, resets the endpoint cache once for a single-process run, prepares, executes, and answers on stdout.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    subgraph Parent["aiperf profile parent (process)"]
        PLAN["Config v2 resolution, sweep and search planning (stage)"]:::stage
        HOOKS["Endpoint control hooks validated against the selected transport (stage)"]:::stage
        ENVELOPE["RunRequestV2 envelope with the complete BenchmarkRun (contract)"]:::store
        RENDER["Terminal response rendering (result)"]:::out
        STDERR["Child stderr re-rendered through the parent subscriber (stage)"]:::stage
        SIGNALS["Shutdown-signal owner (stage)"]:::stage
        PLAN -->|"validates before child launch"| HOOKS
        HOOKS -->|"builds"| ENVELOPE
    end
    subgraph Child["Fresh aiperf --execute-v2 child (process)"]
        DECODE["Bounded decode and static validation (stage)"]:::stage
        RESET["endpoint.reset_kv_cache once, before workload preparation (stage)"]:::stage
        EXECUTE["Preparation and execution (stage)"]:::stage
        DECODE -->|"validated run"| RESET
        RESET -->|"endpoint reset before preparation"| EXECUTE
    end
    ENVELOPE -->|"one RunRequestV2 frame on stdin"| DECODE
    EXECUTE -->|"one terminal response on stdout"| RENDER
    EXECUTE -. "bounded stderr transcript" .-> STDERR
    SIGNALS -. "forwards SIGINT/SIGTERM" .-> DECODE
```

The native parent owns Config v2 resolution, sweep and trial lifecycle,
presentation, the log file, and signal ownership: it blocks shutdown signals
and forwards SIGINT/SIGTERM to the child itself, and it re-renders the child's
bounded stderr transcript through its own subscriber. There is one logical
runner invocation per single run, sweep trial, or adaptive-search trial.

`endpoint.reset_kv_cache` running exactly once, before workload preparation,
is the kind of detail that is wrong if it drifts: running it per worker would
reset the cache mid-run, and running it after preparation would reset a cache
that warmup had already been planned against. Single-process runs execute the
reset inside the runner child before preparation; distributed runs skip that
path and execute their one reset on the distributed controller.

## 3. Logging and the stdout channel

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
    accTitle: Flowchart for log-level resolution and the stdout protocol channel
    accDescr: AIPERF_LOG overrides every level flag and the resolved directive propagates to the re-exec child; the runner child logs to stderr because stdout carries the protocol-v2 channel, and every line also lands in the run log.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    FLAGS["Level flags (input): default INFO<br/>--verbose DEBUG<br/>--extra-verbose TRACE<br/>--log-level explicit"]:::src -->|"resolve into"| RESOLVE["Level resolution (stage)"]:::stage
    ENV["AIPERF_LOG environment directive (input)"]:::src -->|"overrides all flags"| RESOLVE
    RESOLVE -->|"propagates the resolved directive"| CHILD["Re-exec child (stage)"]:::stage
    PROTO["stdout carries the protocol-v2 channel (contract)"]:::store -->|"pushes console output to"| STDERR["Runner-child console on stderr (result)"]:::out
    CHILD -->|"logs to"| STDERR
    RESOLVE -->|"writes every line to"| LOGFILE["Run log: logs/aiperf.log (store)"]:::store
```

The runner child's console-to-stderr rule is not stylistic: its stdout carries
the runner protocol, so a stray `println!` there corrupts a run. The profile
parent's own console logging follows Python AIPerf's console behavior instead.
`AIPERF_LOG` overrides every level flag, the resolved directive propagates to
the re-exec child, and every line is also written to the run log after
`set_log_file` binds it.

## 4. Kubernetes dashboard and reconciliation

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
    accTitle: Flowchart for the Kubernetes dashboard and reconciliation plane
    accDescr: The native dashboard command reads the in-cluster results and dashboard plane, which native sidecar containers serve; the native operator only reconciles the AIPerfJob and AIPerfSweep lifecycle.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    CLI["aiperf kube dashboard (input)"]:::src -->|"queries through"| CLIENT["Native Kubernetes client (stage)"]:::stage
    CLIENT -->|"reads"| SERVICE["In-cluster results and dashboard service (result)"]:::out
    SIDECARS["Native results-server and dashboard containers in the operator deployment (stage)"]:::stage -->|"serve"| SERVICE
    OPERATOR["Native operator (stage)"]:::stage -->|"reconciles"| CRDS["AIPerfJob and AIPerfSweep lifecycle (store)"]:::store
```

`aiperf kube dashboard` is a native CLI command. The in-cluster
results/dashboard plane is served by native `results-server` and `dashboard`
containers in the operator deployment, while the native operator performs
reconciliation only; it is not a public CLI or benchmark execution
owner.

## 5. Introspection commands read the compiled binary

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
    accTitle: Flowchart for introspection commands reading the compiled binary
    accDescr: plugins and metrics render straight from the registries linked into this binary, so a listing is exactly what this binary can execute; feature-gated categories appear only when compiled in.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    PL["aiperf plugins list [category] (input)"]:::src -->|"reads"| REG["Frozen capability registry (store)"]:::store
    REG -->|"renders one row per plugin, sorted by category then id"| ROWS["Plugin listing; feature-gated categories only when compiled in (result)"]:::out
    MT["aiperf metrics list | describe &lt;id&gt; (input)"]:::src -->|"reads"| CAT["Metric definition catalog (store)"]:::store
    CAT -->|"list renders one row per definition, sorted by namespaced id"| MLIST["Metric listing (result):<br/>--markdown emits a docs-ready table"]:::out
    CAT -->|"describe renders one definition's fields"| MDESC["Metric definition detail (result)"]:::out
```

Both commands are render-time reads: they list what the linked registry holds
and execute nothing. These commands are the user-facing half of the
frozen-registry design from
[Extension Registry Architecture](rust-extension-registry.md): what is listed
is what can execute, because both read the same registry.

## 6. Result-analysis commands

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
    accTitle: Flowchart for the result-analysis commands
    accDescr: compare reads one stat per metric from two summary exports and takes its better/worse verdict from the runtime catalog's preferred direction; analyze-trace keeps its JSON contract with linear-interpolation percentiles and population standard deviation.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    CMP["aiperf compare (input)"]:::src -->|"reads"| IN["Two summary exports or their run directories: profile_export_aiperf.json (input)"]:::src
    IN -->|"each metric tag holds unit · avg · percentiles · min · max · std · count · sum"| READ["One stat read per metric from both files (stage)"]:::stage
    READ -->|"reports"| OUT["Both values, absolute delta, percent change (result)"]:::out
    OUT -->|"classified by"| VERD["Better/worse verdict; no direction hard-coded in the command (result)"]:::out
    CATALOG["Runtime metric catalog: preferred direction per metric (store)"]:::store -->|"supplies the preferred direction"| VERD
    AT["aiperf analyze-trace (input)"]:::src -->|"computes"| STAT["Mooncake trace statistics: linear-interpolation percentiles, population standard deviation (stage)"]:::stage
    STAT -->|"preserves"| CONTRACT["JSON report under the command's contract (result)"]:::out
    SB["aiperf speed-bench-report (input)"]:::src -->|"builds"| SBR["SPEED-Bench report from run directories (result)"]:::out
    VAL["aiperf validate mooncake-trace (input)"]:::src -->|"checks"| JV["Mooncake JSONL validation (result)"]:::out
```

Taking the comparison verdict from the catalog's preferred direction means
adding a metric does not require teaching `compare` whether higher is better —
the catalog already says.

## 7. Generation and interaction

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
    accTitle: Flowchart for the generation and interaction commands
    accDescr: synthesize agentic-code keeps dataset.jsonl byte-deterministic while run-directory timestamps stay outside that contract; chat reuses the runtime tokenizer, SSE reader, and clock so it sees what a benchmark would see.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    SYN["aiperf synthesize agentic-code (input)"]:::src -->|"writes"| DET["dataset.jsonl: seeded draw order · Mooncake field order · compact separators · one-decimal floats (result)"]:::out
    DET -->|"satisfies"| OUTC["Deterministic output contract (store)"]:::store
    TS["Run-directory timestamps (input)"]:::src -.->|"intentionally outside"| OUTC
    CHAT["aiperf chat (input)"]:::src -->|"runs as"| C1["OpenAI-compatible interactive and single-shot client (stage)"]:::stage
    C1 -->|"counts tokens with"| C2["Runtime tokenizer (stage)"]:::stage
    C1 -->|"streams with"| C3["Shared SSE reader: split UTF-8 and continued JSON frames (stage)"]:::stage
    C1 -->|"measures with"| C4["One injected clock (stage)"]:::stage
```

`chat` reusing the runtime's tokenizer, SSE reader, and clock rather than a
simplified client is what makes it usable as a debugging tool: what it sees is
what a benchmark would see.

## 8. The Python utility boundary

The public binary owns its complete command surface. `profile`, `config`,
`kube`, `controller`, `worker-group`, and `slurm` do not fall
back to Python. The only public Python processes are the allowlisted
post-processing utilities `aiperf.analyze` and `aiperf.plot`; they run as
isolated modules through `delegate.rs`. The private planner shim and accuracy
or Rust-support shims are not public CLI fallbacks. The `--execute-v2` child is
a Rust process with no in-process Python on the measurement hot path.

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
    accTitle: Flowchart for the Python utility boundary
    accDescr: The native binary owns its complete command surface with no Python fallback; only the analyze and plot utilities spawn isolated Python modules, private support shims are never public fallbacks, and unknown commands are refused before any subprocess starts.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    NAT["Native product commands: profile · config · cache · graph · kube · eval · playback · analyze-trace · compare · chat · validate · speed-bench-report · synthesize · metrics · plugins (stage)"]:::stage
    ROLES["Distributed and cluster roles: controller · worker-group · slurm (stage)"]:::stage
    NAT -->|"never fall back to Python"| HOST["Native engine host (stage)"]:::stage
    ROLES -->|"never fall back to Python"| HOST
    HOST -->|"spawns during search and accuracy runs"| SUPPORT["Private support processes: planner and accuracy shims (stage)"]:::stage
    ALLOW["Public utility allowlist: analyze · plot (input)"]:::src -->|"spawn as isolated external Python modules"| PROC["Python utility processes (result)"]:::out
    UNK["Unknown public commands (input)"]:::src -->|"refused before any subprocess starts"| REFUSE["Command refusal (result)"]:::out
```

The `--execute-v2` and `--worker-group` roles have no in-process Python on the
measurement hot path. The native parent constructs the runnable request, and
the bounded Python support processes cannot replace that ownership.

## 9. Sidecar and diagnostics roles

There is no public `aiperf results-sidecar` command. Controller pods carry a
native `results-sidecar` container that serves the shared results volume so the
operator can recover exported artifacts even after the controller container
exits; the operator deployment's own results service runs as the private native
`--kube-results-server` role. `diagnostics`, `alloc`,
and `syslimits` are likewise not commands but process-level facilities
installed at startup: a SIGUSR1 stack-dump handler, the mimalloc allocator
selection on non-Windows targets, and raising the open-file soft limit to the
inherited hard limit.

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
    accTitle: Flowchart for private sidecar roles and process-level facilities
    accDescr: The controller pod's results sidecar serves exported files from the shared volume so the operator can recover them after the controller exits; diagnostics, allocator selection, and open-file-limit raising are startup facilities, not public commands.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    CTRL["Controller container (stage)"]:::stage -->|"writes exports and a ready marker"| VOL["Shared results volume (store)"]:::store
    VOL -->|"serves listed files"| RS["results-sidecar container: native file server (stage)"]:::stage
    RS -->|"serves artifact recovery"| OP["Operator (result)"]:::out
    START["Process startup (stage)"]:::stage -->|"installs"| DG["SIGUSR1 stack-dump diagnostics (stage)"]:::stage
    START -->|"selects"| AL["mimalloc allocator on non-Windows targets (stage)"]:::stage
    START -->|"raises"| SL["Open-file soft limit to the inherited hard limit (stage)"]:::stage
```

## Code evidence

- Entry point and internal-mode interception: the `aiperf` package's entry
  point, its execute-mode module, and its Kubernetes roles module.
- Routing and public command ownership: the `aiperf` package's dispatch,
  profile, config, and Kubernetes command modules.
- Parent/child logging and signal forwarding: the `aiperf` package's logging,
  signal, and profile modules.
- Control-hook validation and the single-process reset: the `aiperf` package's
  profile module (transport compatibility at request construction) and execute
  mode (one reset before workload preparation), plus the engine crate's
  distributed controller (the distributed reset).
- Native Kubernetes client and dashboard path: the kube crate's client;
  native reconciliation: the kube crate, with its handlers in its operator
  modules.
- Introspection commands: the `aiperf` package's plugin and metric-listing
  modules.
- Result-analysis commands: the `aiperf` package's compare, trace-analysis,
  speed-bench, and validation tool modules.
- Generation and interaction: the `aiperf` package's synthesize tool and chat
  modules.
- Python utility boundary: the `aiperf` package's delegate module and the Python
  analyze and plot utility entry points.
- Sidecar and process facilities: the `aiperf` package's Kubernetes roles
  module (the `--kube-results-sidecar` and `--kube-results-server` roles), the
  operator Helm deployment template, and its diagnostics, allocator, and
  syslimits modules.
