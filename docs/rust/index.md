---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Native AIPerf Overview
---

# Native AIPerf (Experimental)

> [!WARNING]
> The Rust version of AIPerf is experimental and still under active development. Until it is ready, the Python version remains the stable release.
>
> - The Rust CLI is close to the Python CLI, but bugs or missing features can make it behave differently.
> - Bugs can affect reported results.
>
> For the highest-sensitivity benchmarks, confirm results with the Python CLI. The initial release is targeted for around the end of March 2027.

The native build is a single `aiperf` executable written in Rust. Its source lives
in the [`rust/`](https://github.com/ai-dynamo/aiperf/tree/main/rust) directory of
this repository. To install it, follow the
[native README](https://github.com/ai-dynamo/aiperf/blob/main/rust/README.md).
Both builds install a command named `aiperf`, so keep them in separate virtual
environments.

## How to use these pages

The pages in this section cover the native command line and configuration, and
the guides whose native behavior differs from the Python guides. Every other
guide in this documentation site describes the Python version. Most of those
guides also apply to the native build; the
[differences page](differences.md) lists the known exceptions.

When a guide and the native build disagree, the generated references are
authoritative for the native build:

- [Command Line Options](cli-options.md): every native command and flag.
- [Config v2 Options](config-v2-options.md): every declared Config v2 key, with its
  flag and environment-variable forms.
- [Environment Variables](environment-variables.md): the `AIPERF_*` variables the
  native binary reads.

## What is here

- **Reference:** the generated references above, plus [exit codes](reference/cli-exit-codes.md),
  the [live HTTP API](reference/api-endpoints.md), the
  [load generator options](benchmark-modes/timing-modes-reference.md) and
  [reproducibility](reproducibility.md).
- **Tutorials:** native-only features such as the [gRPC transport](tutorials/grpc-transport.md),
  [KServe endpoints](tutorials/kserve.md), the [content server](tutorials/content-server.md),
  [generated agent workloads](tutorials/generated-agent.md) and
  [AgentPerf v2](tutorials/agentperf-v2.md), and native versions of guides such as
  [sweeps](tutorials/sweeps.md) and [Weka trace replay](tutorials/weka-trace.md).
- **Evaluations:** the native [`aiperf eval`](reference/eval-cli.md) command, starting from
  [SWE-bench Verified in one command](tutorials/swebench-verified-one-command.md).
- **Kubernetes:** the native [`aiperf kube`](kubernetes/workflow.md) commands and operator.
- **Architecture:** an [overview of the native runtime](rust-architecture.md) and an
  [internals diagram atlas](diagrams/rust-internals.md) for contributors.
