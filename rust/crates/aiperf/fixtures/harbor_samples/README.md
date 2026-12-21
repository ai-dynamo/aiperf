<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Harbor sample task packages

The ordinary CLI task samples use standard `task.toml` directories. JSON
`task.json` fixtures are used only by programmatic execution tests and have no
CLI route. For a local command-only first run, use
[`../local_task/`](../local_task/) and the
[agentic evaluation guide](../../../../../docs/rust/accuracy/agentic-evals.md).

## Standard task directories

`swe-style/{known-good,bad-patch,no-op}/` contains synthetic SWE-shaped standard
packages; no benchmark corpus bytes are included. Ordinary packages run through
`aiperf eval run` with `dataset.kind: local` or a pinned `git` source. Local task
sources run in Docker.

## Specialized NativeGraph directories

Schema `1.1` `native_graph` task directories are package-vocabulary fixtures,
not public CLI inputs. Each pairs `task.toml` with a `graph.json` program,
`model-bindings.toml`, and `adapters.toml`. No test reads these directories, and
`eval run` refuses these packages.

| Directory | Task |
| --- | --- |
| `native-graph-task/` | `example/ng-code-review` — single-stage review graph |
| `ng-multi-node/` | `ng-bench/multi-stage-analysis` — multi-stage graph |

The CLI, pinned-source, and verifier-isolation tests construct ordinary
standard-task fixtures directly. Executable
programmatic JSON/LocalProcessSandbox coverage lives in
`crates/eval/tests/suite/integration/eval_execution.rs`, not in these fixture consumers.
