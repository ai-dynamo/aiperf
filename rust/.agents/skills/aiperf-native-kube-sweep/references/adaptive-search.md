<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sweep, search and trial contracts

## Trace authoring to execution

Use current Config-v2 schema/CRD projections and native `kube.rs`/`kube/roles.rs`;
local planner options are not automatically supported Kubernetes options. Read the
exact planner implementation for the chosen mode. Do not copy Python AIPerf flag
tables or assume an optional-stack fallback.

| Planning family | Shape and proof concern |
| --- | --- |
| grid | Product of axis lengths; count cheaply before expansion |
| zip | Equal-length paired axes rather than Cartesian product |
| scenarios | Named path-safe distinct authored runs |
| sobol / latin_hypercube | Requested sample design, seed and sampling artifact |
| adaptive_search | Supported planner/search-space/objective contract and iteration bound |
| multiRun | Trial count and seed/warmup policy applied to each actual child |

Check benchmark-rooted dotted paths, supported shorthand and `variables` projection
with the current validator. Redundant prefixes, duplicate paths, invalid ranges and
unsupported combinations must not silently select a different experiment.
Object-map order can change through Kubernetes serialization: order-sensitive
contracts require an explicitly ordered representation.

Current source enforces a 200-variation bound, child-name cap 35, and numRuns 1..=10.
Validate parent naming room and total child count using current rules. Do not
claim a particular rejection happens client-side or operator-side without checking
the actual path; manifest preview does not execute every admission/controller check.
Record failed admission/expansion separately from failed benchmark children.

## Concurrency, failures and restart

Native static sweep submission launches children concurrently and stops launching
not-yet-started work after the applicable failure budget. Existing running children
still require custody. The static Kubernetes path materializes its schedule upfront:
per-cell convergence early-stop is inert there, and the CLI warns about settings it
reroutes or ignores. Settings present in a config are not proof of
spacing/confidence/convergence.
Do not translate local sequential execution into a cluster capacity guarantee.

Adaptive planning can have sequential dependencies between proposed points; verify
actual planner/child/trial concurrency rather than extending that to every sweep.
Preserve the exact max iterations, initialization, random seed, ranges/prior,
objective direction/statistic/pooling, outcome constraints and SLA filters chosen
by the benchmark. Absent constraints can make feasibility vacuous: no filters is
not demonstrated SLA compliance. Objective arrays preserve missing/null positions.

Inspect actual failure policy, terminal buckets and aggregate readiness. Completed,
failed, cancelled and unstarted are distinct denominators. Before replay/reuse on
restart, verify owner and generated-spec/run identity, not deterministic name alone.
A retry must not feed a different child's metrics into planner history.

The anti-nesting invariant is structural: protocol-v2 carries one strict BenchmarkRun,
and parent multiRun orchestration is stripped from individual child execution.
A sweep spec belongs on the proper parent CR, not under a child benchmark where
structural-schema pruning could erase it.

## Search configuration and acceptance

Inspect supported planner discriminators and schema fields for the exact revision.
The native sweep CLI declares its own convergence and search flags; read its
`--help` rather than assuming `profile`'s search, SLO or constraint flags are
accepted. Do not fabricate a successful CLI experiment from YAML fields that parse
but are ignored by that execution venue.

For adaptive work retain full search history: proposed parameters, repeated trials,
objective inputs, feasibility, running best and convergence/termination reason.
Compare the same workload/model/data/precision/seed and installed planner identity.
A frozen benchmark contract cannot be adjusted after failure without authorization.
Inspect raw history and child outputs, not only the current public
status.currentChildRef projection or a compact search-summary API projection.
Missing search proof is unverified, not a pass.

## Results and plotting

Parent status carries phase/counts, runtime/aggregate references and conditions;
full child lineage and aggregate artifacts live in results storage. Inline aggregate
budget is 600,000 bytes by default in the owning environment configuration;
confidence/children may be omitted/truncated there. Download full aggregate,
children manifest and sweep exports (and sampling/search artifacts when applicable).
Do not mistake an inline projection for complete results.

Plotting is a separate output surface: establish resolved autoPlot/plotRequired,
actual execution, exit and ready artifacts. A required plot failure cannot count
as full successful aggregation; disabled plotting is not exercised plotting.
Partial downloads leave useful files but remain failed retrieval. Operator harvest
and pod cleanup can erase ephemeral controller evidence; retain logs early.

## Credential and cancellation boundaries

All sweep families reject credential-bearing axes, headers, URLs and corresponding
variable/scenario content. Fixed credentials use Secret-backed
AIPERF_INJECTED_API_KEY, AIPERF_INJECTED_HEADERS or AIPERF_INJECTED_ENDPOINT_URLS
as applicable, with the current source's redaction/rehydration contract. Inspect
actual persistence and errors; do not claim that a conventional env name proves
every process and artifact is free of secrets.

Cancel a specific child using its observed ID through native cancel, or the parent
with the explicit AIPerfSweep kind, under authority. Variation/trial are not cancel
flags. Observe actual child/parent terminals, remaining jobs and result readiness;
never promise that cancel drains and harvests every result. Parent deletion can
garbage-collect children, while already harvested PVC results have separate
retention/custody. Preserve those distinctions in cleanup and the final report.
