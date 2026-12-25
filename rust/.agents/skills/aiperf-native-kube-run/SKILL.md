---
name: aiperf-native-kube-run
description: Submit, observe and retrieve a single native AIPerf Kubernetes benchmark with explicit cluster identity, job custody and result proof.
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Run a native AIPerf Kubernetes benchmark

This skill covers the native `aiperf kube` commands built from `rust/`. For the
Python AIPerf CLI use the root `aiperf-kube-run` skill; the two CLIs differ in
flags and topology.

Use [verification](../aiperf-verification/SKILL.md) for actual outcomes. Cluster
submission, cancellation, deletion, installation and credential use require their
respective authority. Do not run live workloads for an instruction-only task.

Read [lifecycle.md](references/lifecycle.md) for command addressing,
operator/direct modes, results and cleanup. Preparation belongs to
[kube setup](../aiperf-native-kube-setup/SKILL.md); multi-variation work to
[kube sweep](../aiperf-native-kube-sweep/SKILL.md); diagnosis to
[kube triage](../aiperf-native-kube-triage/SKILL.md).

## Select actual inputs

Record the executable/source version, intended context and benchmark/operator
namespaces, image digest/tag, config and endpoint. Native `aiperf kube` dispatches
in `crates/aiperf/src/kube.rs`; option declarations live in
`canonical_options/kube.rs` and `kube_leaves.rs` under that crate. Check the
installed CLI's `--help` against those sources before relying on a flag.

Namespace must resolve explicitly or from the selected kubeconfig; no implicit
namespace creation/fallback is promised. Use each leaf's declared `--kubeconfig`/
`--kube-context` flags. When client configuration is resolved, a missing explicit
context is an error without ambient fallback. Previews with an explicit namespace
do not establish context validity. Stop if the effective context is ambiguous.
Every kubectl operation uses explicit context, and every namespaced mutation uses
an authorized user namespace.

## Submit, observe, collect

1. Author a Config-v2/CR input. `kube init` prints a scaffold from a named
   template (`--list`, `--search` and `--category` browse them); save it in an
   owned path.
2. Run `kube validate <file>` (or `--files <file>`) offline, with `--output json`
   when a machine-readable result helps. Previewing the rendered manifests with
   `--manifest-dry-run` is distinct from validation, cluster admission and
   actual execution.
3. Run `kube preflight --namespace <ns> --output json` within read authority.
   It can also check a planned config, image, pull secrets, referenced secrets,
   endpoint URL, worker count, placement and submission mode; read its `--help`.
   Inspect the overall result and each check; readiness is not endpoint or
   performance proof.
4. Submit the approved config/image with `kube profile`. In a terminal it follows
   completion and collects results; with `--detach`, or when stdout is not a
   terminal, it returns after submission. Capture the created identity and response.
5. Observe with an explicit job ID and namespace via `attach`, `list` and `logs`.
   Use bounded background watches covering every terminal status; preserve logs
   before pod cleanup.
6. Retrieve results and inspect raw artifacts and semantic counts. Operator storage
   requires terminal harvest/readiness; direct mode requires live pod retrieval.
   A partial download fails the collection; keep the files that landed as
   evidence without calling the collection complete.
7. Cancel/delete only within granted authority after preserving available evidence.
   Cancellation is not a safe pause or guarantee of harvested results. Confirm
   actual resource deletion and stop owned watches; never clean foreign resources.

Do not rely on the per-user last-benchmark record across clusters or concurrent
runs. Use explicit job selectors and retain namespace/context in your notes.
Missing or ambiguous CR targets are errors, not successful no-ops.
