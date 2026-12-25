---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Telemetry and Ancillary Services
---

# Telemetry and Ancillary Services

Four leaf crates sit beside the request path and contribute facts to the same
native-v2 report: GPU telemetry, inference-server `/metrics`, synthetic-media
publication, and network-latency calibration. This is the subsystem detail
behind section 11 of the
[Native Rust Architecture Atlas](rust-high-level-architecture.md).

They share one architectural pattern. **The runtime owns the async task and the
phase barriers; the leaf crate owns decoding and accumulation.** No leaf crate
names a concrete transport — HTTP collection goes through the `MetricsFetcher`
seam, so each depends on the boundary-owned measurement vocabulary rather than
a concrete transport.

## 1. The shared shape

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
    accTitle: Flowchart for the shared telemetry sidecar shape
    accDescr: The runtime owns the async collection task and the phase barriers while each leaf crate owns decoding and accumulation, so no leaf crate names a concrete transport.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    PHASE["Phase driver: supplies the hard barriers (stage)"]:::stage -->|"starts and stops collection"| RUNTIME["Runtime composition: owns the async collection task (stage)"]:::stage
    RUNTIME -->|"fetches HTTP payloads through"| FETCH["Metrics-fetch seam: boundary-owned measurement vocabulary (contract)"]:::store
    FETCH -->|"raw payloads; no transport type crosses"| LEAF["Leaf crate: decoding, accumulation, rollups (stage)"]:::stage
    LEAF -->|"contributes facts"| REPORT["native-v2 report and telemetry artifacts (result)"]:::out
```

This is why `aiperf_results::gpu_telemetry` and `aiperf_results::server_metrics` can be compiled
and tested without the HTTP stack, and why substituting a fetcher in a test does
not require a mock server.

## 2. GPU telemetry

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
    accTitle: Flowchart for GPU telemetry collection around a phase
    accDescr: Counter scrapes are forced at the phase barriers and gauges are sampled on cadence, so each counter delta is attributable to the measured phase; synchronous vendor APIs run on a dedicated bounded worker.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    KIND{"Configured source kind? (decision)"}
    KIND -->|"DCGM endpoint URL"| DCGM["DCGM Prometheus exposition over HTTP (input)"]:::src
    KIND -->|"pynvml collector"| NVML["NVML synchronous vendor API (input)"]:::src
    KIND -->|"amdsmi collector"| AMD["AMD-SMI synchronous vendor API (input)"]:::src
    NVML -->|"dispatched to"| VENDOR["Dedicated bounded vendor worker (stage)"]:::stage
    AMD -->|"dispatched to"| VENDOR
    START["Phase barrier: before issuance (stage)"]:::stage -->|"forces"| OPEN["Forced opening counter scrape of every source (stage)"]:::stage
    DCGM -->|"scraped at both barriers and on cadence"| OPEN
    VENDOR -->|"synchronous samples off the async executor"| OPEN
    OPEN -->|"during the phase"| GAUGE["Gauge sampling on the injected clock cadence (stage)"]:::stage
    GAUGE -->|"phase barrier: after all returns"| CLOSE["Forced closing counter scrape (stage)"]:::stage
    CLOSE -->|"counter deltas and gauge distributions"| ROLL["Efficiency rollups (stage)"]:::stage
    ROLL -->|"joins"| REPORT["native-v2 report with request metrics (result)"]:::out
```

Counters are scraped at hard barriers and gauges are sampled on cadence, because
they answer different questions: a counter delta needs exact endpoints, while a
gauge needs a distribution over the window. Forcing the opening scrape *before
issuance* and the closing scrape *after all returns* is what makes the counter
delta attributable to the measured phase rather than to phase setup.

Synchronous vendor APIs (NVML, AMD-SMI) run on a dedicated bounded worker rather
than blocking the runtime's executor.

### DCGM decoding rules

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
    accTitle: Flowchart for DCGM exposition decoding rules
    accDescr: Raw DCGM exposition becomes accumulator records through six ordered rules, from supported-field filtering to collector scaling.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    EXP["DCGM Prometheus exposition (input)"]:::src -->|"raw exposition lines"| FILTER["Supported-field filtering (stage)"]:::stage
    FILTER -->|"kept samples"| STAMP["One timestamp per scrape (stage)"]:::stage
    STAMP -->|"stamped snapshot"| NORMAL["Counter _total normalization (stage)"]:::stage
    NORMAL -->|"grouped per GPU"| META["Metadata extraction (stage)"]:::stage
    META -->|"finite values only"| FINITE["Finite-value filtering (stage)"]:::stage
    FINITE -->|"scaled values"| SCALE["Collector scaling (stage)"]:::stage
    SCALE -->|"normalized records"| ACCUM["GPU telemetry accumulator (store)"]:::store
```

### Custom metrics CSV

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
    accTitle: Flowchart for custom DCGM metrics CSV loading
    accDescr: A custom metrics CSV produces both decoder fields and accumulator specs; only registered names surface, and a missing file fails closed before any source starts.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    CSV["Custom DCGM metrics CSV from --gpu-telemetry &lt;file&gt;.csv (input)"]:::src -->|"loaded once at startup"| LOAD["CSV load: two products (stage)"]:::stage
    LOAD -->|"injected into the DCGM decoder"| FIELDS["Decoder field map: DCGM_FI_ source field to typed custom field (data)"]:::src
    LOAD -->|"registered with the accumulator"| SPECS["Metric specs: name, unit, gauge or counter kind (data)"]:::src
    FIELDS -->|"a scraped value whose name has no registered spec"| DROP["Silently dropped from the summary (result)"]:::out
    SPECS -->|"the summarizer iterates registered specs only"| SUM["Summarizer (stage)"]:::stage
    SUM -->|"custom signals with inferred units"| REPORT["native-v2 telemetry summary (result)"]:::out
    MISS["Missing or unreadable CSV path (input)"]:::src -->|"fails closed before any source starts"| HARD["Hard load error (result)"]:::out
```

Only the built-in `DCGM_METRICS` source fields are decoded by default, so a CSV
is how additional exporter fields become visible. Both products are needed:
injecting the decoder field alone would extract a value nothing surfaces, and
registering a spec alone would surface a name nothing scrapes.

## 3. Server metrics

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
    accTitle: Flowchart for server-metrics endpoint compatibility
    accDescr: The sequential scrape source classifies each endpoint's dialect once; a non-Prometheus response gets exactly one compatibility retry before the endpoint is terminally excluded.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    PHASE["Phase orchestration: barriers and the sequential scrape task (stage)"]:::stage -->|"drives scrapes on the injected clock"| SRC["Clock-injected HTTP source (stage)"]:::stage
    SRC -->|"fetches through the metrics-fetch seam"| DIAL{"Prometheus exposition? (decision)"}
    DIAL -->|"OpenMetrics text, falling back to the classic parser"| PARSE["Prometheus text parsing (stage)"]:::stage
    DIAL -->|"classic text"| PARSE
    DIAL -->|"JSON content type or unparseable body"| COMPAT["One-shot retry at the /prometheus/metrics compatibility path (stage)"]:::stage
    COMPAT -->|"valid exposition on the retry"| PARSE
    COMPAT -->|"still not Prometheus"| TERM["Terminal incompatibility: the endpoint stops being scraped (result)"]:::out
    PARSE -->|"typed samples"| UNIT["Priority-ordered unit inference (stage)"]:::stage
    PARSE -->|"cumulative histogram buckets"| HISTOGRAM["Histogram percentile estimation (stage)"]:::stage
    PARSE -->|"typed per-endpoint view"| ATLAS["Backend-neutral derived-metric atlas: vLLM and SGLang name mapping (stage)"]:::stage
    UNIT -->|"inferred units"| AGG["Phase-scoped server aggregation (store)"]:::store
    HISTOGRAM -->|"estimated percentiles"| AGG
    ATLAS -->|"derived per-endpoint metrics"| AGG
```

Parser, unit-inference, source, and derived-metric atlas policies are all traits
(unit inference is owned by `aiperf_core::model::report::export_sdk`), so additional
exposition dialects and inference engines stay injectable rather than requiring
edits to a central match.

Terminal incompatibility classification matters operationally: an endpoint that
serves JSON where Prometheus text was expected is diagnosed once and stops being
scraped, rather than logging a parse failure every interval for the whole run.

### Histogram percentile estimation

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
    accTitle: Flowchart for histogram percentile estimation
    accDescr: Cumulative-bucket histograms become percentiles by anchoring generated observations to the exact histogram sum before NumPy-compatible linear interpolation.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    CUM["Classic Prometheus histogram: cumulative buckets, no observations (input)"]:::src
    CUM -->|"continuous scrape intervals"| LEARN["Single-bucket means and variance learned per interval (stage)"]:::stage
    CUM -->|"phase boundaries"| DELTA["Total cumulative-bucket deltas for the phase window (stage)"]:::stage
    LEARN -->|"bucket mean estimates"| OBS["Generated observations anchored to the exact histogram sum (stage)"]:::stage
    DELTA -->|"total count and sum"| OBS
    OBS -->|"linear interpolation"| PERC["NumPy-compatible linear percentiles (result)"]:::out
```

The histogram path is the subtle one. Classic Prometheus histograms expose
cumulative buckets, not observations, so percentiles must be *estimated*.
Anchoring the generated observations to the exact histogram sum is what keeps
the estimate's mean correct even when bucket boundaries are coarse.

## 4. Synthetic media publication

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
    accTitle: Flowchart for synthetic media publication
    accDescr: Images and video are published as small URLs from one run-owned, path-confined content server while audio stays inline as the OpenAI input_audio shape requires.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    GEN["Generated multimodal content (input)"]:::src -->|"published per media format"| PUB{"Synthetic-media publication seam (decision)"}
    PUB -->|"images and video"| SERVE["Content-server publication: persist and return a small HTTP URL (stage)"]:::stage
    PUB -->|"audio"| INLINE["Inline base64 audio in the request body (data)"]:::src
    SERVE -->|"served by"| SRV["One run-owned content server (stage)"]:::stage
    SRV -->|"streams only"| CONF["A path-confined directory (store)"]:::store
    SRV -->|"answers health checks at /healthz"| HEALTH["Health probe responses (result)"]:::out
    SRV -->|"retains"| RECORDS["Bounded full-lifecycle request records (store)"]:::store
```

Publishing images and video as URLs keeps request bodies small; audio cannot
take that route because the OpenAI `input_audio` shape requires inline data. The
server is path-confined, which is the containment property that lets it serve
generated content without becoming a general file server.

## 5. Network-latency calibration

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
    accTitle: Flowchart for network-latency calibration
    accDescr: Each sample opens a fresh TCP connection after one resolution, failures are retained without failing the run, and the resolved mean RTT feeds network-adjusted metrics that merge per worker group in the distributed final report.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    RESOLVE["Resolve the target address once (stage)"]:::stage -->|"keeps DNS out of the measured samples"| SAMPLE["Each sample opens a fresh plain TCP connection (stage)"]:::stage
    SAMPLE -->|"successful connect round trips"| MEAN["One flat mean over successful samples (stage)"]:::stage
    SAMPLE -->|"retained without failing the benchmark"| FAILS["Failure details (store)"]:::store
    MEAN -->|"resolves the worker group's RTT for"| ADJ["Network-adjusted request metrics (result)"]:::out
    ADJ -->|"in distributed runs each record is adjusted by its own group's RTT; a group with no measured RTT is warned and excluded"| DIST["Distributed final report (result)"]:::out
```

A fresh connection per sample is the point: reusing one would measure the
round-trip of an already-established socket, which is not the quantity being
calibrated. Resolving once keeps DNS out of the measured samples. In distributed
runs the resolved RTT travels with each worker group's records into the final
report, so the merged network-adjusted metrics adjust each record by its own
group's RTT; a group whose probes all failed is warned about and excluded from
the adjusted view.

## 6. What these are not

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
    accTitle: Flowchart for telemetry sidecar coverage
    accDescr: Telemetry sidecars are bounded by the phase window rather than by request outcomes, so a run with zero successful requests still produces a valid telemetry window.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    ARE["Phase sidecars (stage)"]:::stage -->|"sample at the boundaries and on cadence"| COVER["Coverage is the phase window (stage)"]:::stage
    NOTOBS["Not request observers (stage)"]:::stage -->|"never see individual requests"| INDEP["Coverage is independent of which requests completed (stage)"]:::stage
    COVER -->|"covers the whole phase window"| VALID["A run with zero successful requests still produces a valid telemetry window (result)"]:::out
    INDEP -->|"survives zero successful requests"| VALID
```

Keeping telemetry off the `RequestObserver` seam is deliberate. Sidecar coverage
is a property of time, not of request outcomes, so a failing run still yields
usable GPU and server-side data — often exactly when it is most needed.

## Code evidence

GPU telemetry — its crate boundary and fetcher seam, collector, vendor worker,
DCGM decoding rules and custom-metrics CSV loading — lives in
`aiperf_results::gpu_telemetry`, while barrier-driven collection and runtime
composition are assembled in the engine crate's capture layer; server metrics,
its crate boundary, HTTP source policy and histogram estimation live in
`aiperf_results::server_metrics`, with unit inference owned by
`aiperf_core::model::report::export_sdk`; and the content server, publisher and
network-latency calibration live in the engine crate.
