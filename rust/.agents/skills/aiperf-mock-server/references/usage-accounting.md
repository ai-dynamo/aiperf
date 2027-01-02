<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Extended usage wire and metric proof

Read mock config.rs, models.rs and handlers' apply_usage_fields plus the native
endpoint UsageView/metric consumers. These controls inject fixed values; zero
normally omits the corresponding subfield instead of asserting an observed zero.
The default `--cache-reporting simulated` (Python AIPerf's mock usage shape) always emits
`prompt_tokens_details.cached_tokens` (fabricated 30-60%) and
`completion_tokens_details` (reasoning/accepted/rejected prediction); the
`--usage-*` knobs override those values, and `off`/`zero` reshape or omit the
prompt block.

| Flag suffix after --usage- | Wire location/key | Native metric |
| --- | --- | --- |
| cache-write-tokens | cache_creation_input_tokens | usage_prompt_cache_write_tokens |
| cache-miss-tokens | prompt_cache_miss_tokens | usage_prompt_cache_miss_tokens |
| cache-read-tokens | Anthropic cache_read_input_tokens; OpenAI uses prompt_tokens_details.cached_tokens | Dialect-specific cache accounting |
| prompt-audio-tokens | prompt_tokens_details.audio_tokens | usage_prompt_audio_tokens |
| completion-audio-tokens | completion_tokens_details.audio_tokens | usage_completion_audio_tokens |
| prompt-audio-seconds | prompt_audio_seconds | usage_prompt_audio_seconds |
| accepted-prediction-tokens | completion_tokens_details.accepted_prediction_tokens | usage_accepted_prediction_tokens |
| rejected-prediction-tokens | completion_tokens_details.rejected_prediction_tokens | usage_rejected_prediction_tokens |
| tool-use-prompt-tokens | toolUsePromptTokenCount (exact case) | usage_tool_use_prompt_tokens |

Use distinct nonzero fixture values to catch swapped/missing fields. For streaming,
request server usage through the native option/config that sets include_usage;
a missing terminal usage chunk is not an omitted metric default. Preserve
Anthropic versus OpenAI dialect differences rather than demanding identical keys.
Anthropic split-usage, trailing usage delay and speculative-decode fixtures have
separate source-defined behavior; select them explicitly when that is the claim.

`crates/aiperf/tests/e2e/test_usage_fields.rs` owns worked native assertions. Inspect
raw usage packets, parsed record metrics and every requested aggregate artifact.
Check averages/totals against actual included request counts and finite values;
warmup, errors or filtered records can change denominators. Exclude usage/DONE
frames from generated-token ITL/OSL timing. Source presence or a synthetic usage
field on the mock alone does not prove the native consumer exported it.
