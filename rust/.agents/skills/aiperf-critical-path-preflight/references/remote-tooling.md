<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Remote hosts, schedulers and connected tools

Slow AIPerf proof often runs somewhere other than the editing machine: your remote
build/test host, your CI or remote runner, your job scheduler, a Kubernetes cluster
or a container host. Whatever tools connect you to them, inspect the live advertised
schema and the actual tool implementation when a claim depends on its semantics. A
tool name or an old checkout of its source is not proof the installed version
supports a behavior. Do not reset or reload shared daemons mid-job, and do not
route a denied operation through another tool or agent.

## Select a useful boundary

| Need | Discovery/preparation and required evidence |
| --- | --- |
| Credentials/capacity | Passive preflight, inventory and quota checks; separate auth failure, transport failure and confirmed empty results |
| Cache/toolchain | Host probe and repository toolchain/cache config; inspect actual target and current tenancy |
| Build/tests | Advertised package/test target, exact flags/environment; committed inputs and selected nonzero behavioral scope |
| Inference prerequisites | Actual image/wheel/model revision discovery in your image registry or model store, and authorized transfer; directory presence alone is not revision verification |
| Deployments | Read-only preflight/stack diagnosis, then separately authorized deploy and actual endpoint proof |
| Benchmarks | Existing recipes/dry-run, immutable benchmark contract, authorized submit, literal job/output identities and raw results |
| PR/base changes | Head-bound CI run discovery and expected-job completeness, plus base-ref observation; pending repair/merge custody |

Allocations, downloads, installs, image pushes, deployments and cleanup require
their own authority. Scratch and cache locations come from discovery on the actual
host or session, not from a remembered path. Reuse compatible artifacts instead of
warming blindly or cleaning another lane's target. CPU-only source/instruction work
does not justify native builds or GPU allocation.

## Launch and observe asynchronously

Treat launch receipts as queued/running until terminal status and raw diagnostics
establish the outcome. Retain job/session IDs, command, target and log paths before
leaving a launch. A tool may return a monitor command, a job-status route, or a
blocking result; use what the installed version actually supports. An advertised
wait or CI wrapper that is disabled is not a polling mechanism.

Run slow remote commands detached and observe them through completion
notifications or a bounded watcher. Keep short foreground calls inside the tool's
current limit; do not raise a timeout to block the coordinator. On the first status
check inspect startup output AND the existence of the owned process or session.
Watch filters cover success, failures, timeout/cancel and unexpected exits; a silent
filtered stream is not proof of progress. Text typed into a terminal multiplexer is
not a completed command. Arrange an actual terminal marker or status where the
route lacks one, and verify that output redirection really created the owned log.

Event streams are best-effort. Use bounded status/log probes for reconciliation,
not rapid polling loops or duplicate watches when completion delivery exists.
Observation timeout or connection loss does not mean the remote process died.
Before retrying an uncertain launch, reconcile its job identity and actual resources.

## Source/executable identity

Inspect actual Cargo flags, locks, environment and target/cache policy rather than
assuming wrapper defaults. A verified sync stamp binds the last transferred tree;
it is not continuous immutability. A HEAD comparison does not prove dirty contents
or that the executable was rebuilt. Remote copies can omit `.git`, and some hosts
record only provenance for a sync. Record those limitations and establish the
required consumed input/executable identity through the supported route.

Protect executing inputs while owners integrate upstream. Sync receipts, freeze
checks and change-classification helpers provide diagnostics, not universal
acceptance. Carry unaffected results by input/claim equivalence with original
measured identities; recheck changes that affect fixtures, features, toolchain,
generated assets or environment. Neither touching sources nor cold rebuilding
everything is the default.

A locked benchmark spec fixes parameters, not binary, endpoint, model or hardware.
Confirm native CLI compatibility and actual executable, environment, model revision,
endpoint, workload and artifact provenance. Comparison summaries do not establish
matched conditions. An import helper may return instructions rather than execute;
read its actual response before claiming image/model preparation completed.

## Recovery and cleanup

Preserve terminal logs/receipts and partial results. Inspect current ownership:
discovered sessions and tracked mock-server PIDs can belong to other runs. One
owner controls mutable shared instances; stopping or replacing a tracked pointer
does not prove the prior process stopped. Inspect cleanup scope before releasing an
allocation, deleting a namespace or syncing with deletion semantics. Select what you
stop by a name or PID you own, never by a shared attribute such as an image or
binary name.

Agent sandbox modes can inject credentials and change mounts or execution topology.
Use them only with explicit credential-sharing authority and understood isolation.
Ordinary execution uses the supported shell/container route whose custody and
logging are known. Never create tunnels, copy credentials, weaken isolation or
restart a daemon simply to avoid an approval or an unavailable capability.
