<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Tool-call and live-agent fixtures

Read `crates/mock-server/src/config.rs` and handlers for selected scripts and their
mutual exclusions. A mock produces model responses; it does not execute emitted
commands or prove verifier/task success. Enabling a script is not tool-execution
authority for its consumer.

## Probabilistic function calls

--tool-call-rate is a seeded 0..1 probability, disabled at zero. Name and JSON
argument-string controls default to get_weather and a location fixture. OpenAI
function.arguments is a JSON string, not an object. Content can accompany a call;
finish_reason becomes tool_calls and usage includes toolUsePromptTokenCount.

Nonstream uses choices[].message.tool_calls with provider ID/type/name/arguments.
Streaming splits arguments across indexed deltas: initial ID/name/type plus partial
arguments, then remaining arguments and terminal finish reason. Reconstruct by
index/ID before parsing JSON; do not treat fragmented arguments as malformed or
sum tool metadata frames as generated text tokens.

Use `crates/aiperf/tests/e2e/test_tool_calls.rs` for current native recipes. Inspect
both raw streaming/nonstream content, merged arguments/identity/finish reason,
usage and aggregate metrics. Probabilistic draws and arrival order need fixed seeds
and controlled scope; a few requests without a call do not disprove the feature.

## Deterministic scripts

--chat-tool-script emits general_shell_v1 with a stable provider ID and command
arguments, then accepted/stop only after a matching role:tool response. Missing/
wrong IDs repeat the call. The command fixture defaults to a test-file write;
override it only under the benchmark's actual tool/task authority. The mock itself
does not perform the write. --request-capture-capacity can support exact message
prefix/call/reply assertions; it is bounded sensitive request data.

The parallel Echo script uses timed Axum streaming, not fast/blocking/uring/
ludicrous-speed or nonstream. It emits two ordinary timed content deltas, distinct
indexed Echo calls and only then submit after both correlated replies. Trailing
usage delay, fixed content/tokens and script mutual exclusions are part of the
fixture. Inspect each response ID and timing boundary. Native Echo's no-I/O zero
execution duration does not prove positive-duration overlap; Exclusive SWE tool
execution can serialize. Summed tool durations are not wall-clock elapsed time.

Additional echo/delegate/bash and Codex-bridge scripts are source-defined native
agent fixtures. Read their exact response format, loop termination and command
bounds rather than substituting a different script that merely reaches exit 0.
Never silently alter a frozen benchmark or grant broader tools to make a fixture
pass. Retain actual executed tool receipts, final task/grade and failure evidence
separately from mock response assertions.
