<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Agent tool contract v1

`echo_v1` is a pure native named tool: its JSON arguments are `{"text": string}` and its JSON result is `{"text": same string}`. It neither launches a process nor opens a file or network connection. A selected `tools = ["echo_v1"]` policy exposes exactly one Chat function declaration; a model-supplied function name alone cannot authorize a tool. A call retains the provider's validated `tool_call_id`, and its result enters the next Chat request as a `role=tool` message with JSON content.

The supported JSON-Schema subset is deliberately closed: `type` is only `object` or `string`; object schemas must explicitly supply `properties`, `required`, and `additionalProperties: false`; string leaves may supply no other keywords, including null-valued object keywords. Objects have 1–32 properties. All property names are nonempty and bounded to 256 bytes. Unknown keywords, references, extra fields, duplicate/missing required keys, and non-string values fail admission before execution. The argument JSON is at most 65,536 bytes and each text value at most 32,768 UTF-8 bytes. The contract is a validator, not an implementation of general JSON Schema.

The selected tool's schema is in [`echo_v1.schema.json`](echo_v1.schema.json). The JSON result is a tool observation, never a Harbor verifier score; successful environment-free runs have `quality: not_applicable` and no `verified_score`. Shell selection requires a guarded Docker task and cannot be combined with environment-free tools.
