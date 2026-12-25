<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Per-Request Speculative-Decoding Acceptance

When an inference server runs speculative decoding, it can report how well the
draft model did on each request: how many draft tokens it proposed, how many
were accepted, and the distribution of accepted-draft counts per verify step.
AIPerf captures this as an **engine-neutral per-request record** so the metrics
layer can reason about acceptance without knowing which engine produced it.

This page documents the record, the adapter interface that fills it, and the
supported engines: vLLM, TensorRT-LLM, SGLang, and llama.cpp. They emit genuinely different
payloads -- different field names and different placement in the response -- and
the adapter layer is what keeps that difference from reaching the metrics layer.

## The engine-neutral record

`SpecDecodeAcceptanceRecord`
([`src/aiperf/common/models/spec_decode_models.py`](https://github.com/ai-dynamo/aiperf/blob/main/src/aiperf/common/models/spec_decode_models.py))
is one record per request, attached to `ParsedResponseRecord.spec_decode_acceptance`.
It is deliberately **tree-agnostic** (a histogram, not per-position arrays) and
**adaptive-safe** (no fixed `k` assumption) so it survives variable-length
drafting such as DSpark-style adaptive verification.

| Field | Description |
| --- | --- |
| `engine` | Serving engine that produced the stats: `vllm`, `tensorrt_llm`, `sglang`, or `llamacpp`. Set by the adapter for provenance; no metric branches on it. |
| `mean_acceptance_length` | Mean tokens per verify step including the bonus token: `1 + num_accepted_draft_tokens / num_spec_steps`. Ranges `1.0` … `num_spec_tokens + 1`. `None` when the engine reports no per-step data (llama.cpp). |
| `draft_acceptance_rate` | `num_accepted_draft_tokens / num_draft_tokens`. Draft-only. |
| `acceptance_histogram` | Sparse `{accepted_draft_count: num_steps}` map with **integer** keys. Zero-count buckets omitted. Excludes the bonus token. `None` when the engine reports no per-step data. |
| `num_accepted_draft_tokens` | Total accepted draft tokens (excludes bonus). |
| `num_draft_tokens` | Total proposed draft tokens counted toward acceptance (the denominator of `draft_acceptance_rate`). Engines that discard some proposals before counting report the post-adjustment total; see the engine section. |
| `num_spec_steps` | Number of verify steps. Equals the sum of the histogram counts when a histogram is present. `None` when the engine reports no per-step data. |
| `num_spec_tokens` | Maximum draft length per step (`k`) when the engine has a fixed per-step bound. `None` (the field is optional) when the engine reports no fixed bound, e.g. fully variable-length drafting. |
| `completion_tokens` | Output tokens for the request, copied from the response `usage` so a consumer holding only this record can normalize acceptance against output length. `None` when the response carried no usage. |
| `per_step_accepted` / `per_step_drafted` | Ordered arrays, one entry per verify step (a temporal axis — not positions in a draft tree). Present only when the engine reports per-step data; `None` otherwise. |

`num_spec_steps`, `mean_acceptance_length`, and `acceptance_histogram` are all set
or all `None`, and the per-step arrays require `num_spec_steps`. The record rejects
anything in between, so a null in one of these fields of a vLLM payload drops the
record with a warning instead of passing as aggregate-only.

Descriptions here are engine-neutral; how a specific engine populates them (field
names, which level emits the per-step arrays, counting caveats) lives in that
engine's section below.

## The adapter interface

An adapter is the **only** component that knows an engine's on-the-wire
spec-decode shape. It reads the raw payload captured on the parsed responses
(`ParsedResponse.spec_decode_stats`) and returns a `SpecDecodeAcceptanceRecord`,
so nothing engine-specific leaks into the metrics layer.

Adapters are a plugin category (`spec_decode_adapter`) and are resolved by
**auto-detection**: AIPerf never learns which engine it is pointed at, so every
payload is offered to every registered adapter, and each recognizes its own by
an engine-specific signature. Both methods are classmethods (adapters are
stateless).

Detection therefore depends on those signatures being **disjoint**, and each
adapter's signature must contain at least one key the other engines do not emit.
The current signatures are:

| Adapter | Signature keys |
| --- | --- |
| vLLM | `acceptance_histogram`, `num_spec_steps`, `mean_acceptance_length` |
| TensorRT-LLM | `total_accepted_draft_tokens`, `total_draft_tokens` |
| SGLang | `spec_num_correct_drafts`, `spec_num_proposed_drafts`, `spec_verify_ct` |
| llama.cpp | `prompt_n`, `predicted_n` (inside top-level `timings`) |

`mean_acceptance_length` is load-bearing: the other two vLLM keys are also
emitted by TensorRT-LLM, so a signature without it lets the vLLM adapter claim
a TRT-LLM payload. Its `adapt()` then raises `KeyError` on the missing key, so
every TRT-LLM record is dropped with only a warning in the log.

Plugin **priority does not order detection**: `priority` resolves conflicts only
between plugins registering the same *name*, so `iter_all` yields declaration
order from `plugins.yaml`. Rather than let YAML line order decide, the parser
collects every match and, if more than one adapter claims a payload, logs a
warning and produces **no record** — an ambiguous payload is a bug in AIPerf's
signatures, and dropping it is better than attributing it arbitrarily.

```python
@runtime_checkable
class SpecDecodeAdapterProtocol(Protocol):
    collapses_cumulative_stream: ClassVar[bool] = False

    @classmethod
    def can_adapt(cls, responses: list[ParsedResponse]) -> bool: ...
    @classmethod
    def adapt(cls, responses: list[ParsedResponse]) -> SpecDecodeAcceptanceRecord | None: ...
```

Several payloads on one request normally mean several sequences, so the parser
produces no record. An engine that instead repeats running totals on every chunk
sets `collapses_cumulative_stream = True` on its adapter, and the last payload is
used. This applies only when the request is known to generate one sequence and
`can_adapt` recognizes every payload on its own. The attribute is optional and
defaults to `False`.

```mermaid
flowchart LR
    R["Raw response<br/>root metrics.speculative_decoding (vLLM)<br/>or choices[].speculative_decoding (TRT-LLM)<br/>or sglext.spec_tokens_details (SGLang)<br/>or top-level timings (llama.cpp)"]
    P["ParsedResponse<br/>.spec_decode_stats (raw dict)"]
    A["Engine adapter<br/>(auto-detected)"]
    N["SpecDecodeAcceptanceRecord<br/>(engine-neutral)"]
    M["Metrics layer"]
    R -->|endpoint parse| P -->|can_adapt / adapt| A --> N --> M
```

## The vLLM adapter

`VLLMSpecDecodeAdapter` reads vLLM's response-root `metrics.speculative_decoding`
object, emitted when the server runs with `--per-request-spec-decode-metrics`
(`summary` or `detailed`). The field names and shape track vLLM PR
[#48915](https://github.com/vllm-project/vllm/pull/48915); its *Per-Request
Acceptance Metrics* feature doc is the authoritative wire-format reference. It is
present on chat and completions, streaming and non-streaming; in streaming it
rides the trailing `include_usage` chunk (empty `choices`) at the response root.

On the Responses API (`/v1/responses`) the payload sits on the response object:
at the body root non-streaming, and under the terminal `response.completed`
event's `response` key streaming (`response.incomplete` when `max_output_tokens`
cuts the stream off). Only that terminal event is read, so the
full-response-bearing `response.created` / `response.in_progress` events never
add a second carrier, and capture does not depend on `include_usage`. This
requires a vLLM build that includes
[vllm-project/vllm#58656](https://github.com/vllm-project/vllm/pull/58656)
(pending at the time of writing); earlier versions return
`metrics.speculative_decoding: null` on `/v1/responses`, and AIPerf reports no
acceptance metrics.

For chat and completions, vLLM emits the trailing chunk only when
`stream_options.include_usage` is set, so AIPerf requests it on every streaming
chat/completions run -- not just when
`--use-server-token-count` is on, which would otherwise silently drop the
metrics. The chunk carries no content, so it is excluded from timing metrics via
`ParsedResponseRecord.content_responses`, and token counting still follows the
`use_server_token_count` config rather than the presence of `usage`. To opt out,
set the field explicitly: `--extra-inputs '{"stream_options":
{"include_usage": false}}'`.

The wire object maps to the record one-to-one, except:

- **`acceptance_histogram` is a dense `list[int]`** -- index `j` holds the number
  of verify steps that accepted exactly `j` draft tokens (length
  `num_spec_tokens + 1`). AIPerf inflates it into the record's sparse
  `{j: count}` map, dropping zero-count buckets.
- **`completion_tokens`** is copied from the response `usage` (not the payload)
  so the record trace carries it next to acceptance; no metric consumes it yet.
  `None` when the server omits usage.
- **`num_draft_tokens`** is vLLM's post-adjustment count: drafts invalidated by
  structured-output/grammar constraints are already subtracted server-side.
- **`num_spec_tokens`** is always present (the configured `num_speculative_tokens`);
  vLLM's DSpark/DFlash drafters are fixed-block, so `k` stays defined even there.
- The `detailed` level adds `per_step_accepted` / `per_step_drafted`; `summary`
  omits them (they stay `None`).
- `mean_acceptance_length` / `draft_acceptance_rate` are taken verbatim
  (the server already computes them safely).

### Missing-field and edge cases

- **Field absent** (spec decode off, or per-request reporting not enabled): the
  record is `None` and dependent metrics simply do not show. This is the common
  case and is not an error.
- **Zero-step** (`num_spec_steps == 0`): the record is `None`. vLLM always
  sends a payload, even for a request that never ran a verify step
  (`max_tokens: 1`, EOS as the first token, an NGram drafter that never
  matched), while TensorRT-LLM sends none. AIPerf drops the vLLM record, so the
  per-request metrics average only over requests that speculated instead of
  counting these as acceptance length 1.0 and rate 0%. The drop is logged at
  debug only and counted in
  [`spec_decode_zero_step_requests`](../metrics-reference.md#zero-step-requests).
  The raw payload is still visible on the wire and in `--export-level raw`
  output. A zero-step payload must also report zero drafts; one with
  `num_draft_tokens > 0` is malformed (see below).
- **Fully-rejected** (`num_spec_steps > 0`, every step in bucket `j=0`):
  reported verbatim (`{0: N}` histogram, `mean_acceptance_length == 1.0`,
  `draft_acceptance_rate == 0.0`). This is real speculation that failed, so it
  counts.
- **Malformed payload**: the adapter degrades to `None` rather than raising, so
  one bad response cannot abort a run. Records whose aggregate counts contradict
  each other (histogram not summing to `num_spec_steps`, etc.) are rejected the
  same way.
- **`n > 1`**: vLLM populates `metrics.speculative_decoding` only when the stats
  are attributable to a single generation stream, leaving it `null` otherwise --
  for `n > 1` on both endpoints, and additionally for **multi-prompt** requests
  on completions (`prompt: ["a", "b"]`), where timestamps would span prompts.
  Because the object is at the response root -- not per-choice -- AIPerf simply
  reads it as present or absent, and such requests yield no record. AIPerf also
  drops the record for every engine when a request generates more than one
  sequence: `n > 1`, or a completions request with several prompts
  (`--batch-size-text` above 1).
- **Behind Dynamo** the custom field is currently stripped, so this path is
  direct-to-vLLM only.

## The TensorRT-LLM adapter

`TRTLLMSpecDecodeAdapter` reads TensorRT-LLM's **per-choice**
`speculative_decoding` object. Unlike vLLM's, it rides the choice rather than the
response root — the placement TRT-LLM already uses for its
`avg_decoded_tokens_per_iter` field. In streaming it arrives on the **terminal
chunk's choice** (the one carrying `finish_reason`), not on a trailing usage
chunk.

```json
{
  "index": 0,
  "message": {"role": "assistant", "content": "..."},
  "finish_reason": "stop",
  "avg_decoded_tokens_per_iter": 2.1,
  "speculative_decoding": {
    "acceptance_rate": 0.5,
    "total_accepted_draft_tokens": 30,
    "total_draft_tokens": 60,
    "num_spec_steps": 20,
    "acceptance_histogram": [8, 0, 6, 6],
    "num_spec_tokens": 3
  }
}
```

Read that as: 20 verify steps; 8 accepted nothing, 6 accepted 2 drafts, 6
accepted all 3. So 30 accepted of 60 proposed, and 2.5 tokens emitted per step
instead of 1.

The mapping to the record differs from vLLM's in three ways:

- **Different field names.** `acceptance_rate` → `draft_acceptance_rate`,
  `total_accepted_draft_tokens` → `num_accepted_draft_tokens`,
  `total_draft_tokens` → `num_draft_tokens`. These are TensorRT-LLM's own names
  for the quantities, already used internally for the same counters.
- **`mean_acceptance_length` is derived, not read.** TRT-LLM does not report
  it. Its per-choice `avg_decoded_tokens_per_iter` is a different quantity: it
  averages decoded tokens over every decoding iteration, including iterations
  that drafted nothing, so it reads lower whenever some iterations did not
  draft. The adapter computes `1 + num_accepted_draft_tokens / num_spec_steps` — the
  record's own definition — so the reported length can never contradict the
  histogram it sits beside.
- **`per_step_accepted` / `per_step_drafted` are never populated.** TRT-LLM keeps
  per-*position* vectors (a survival curve), not per-step sequences, so it has no
  per-step data to report. This is a real fidelity gap versus vLLM's `detailed`
  level.

`acceptance_histogram` uses the same dense `list[int]` encoding as vLLM's and is
inflated by the same shared helper.

### Enabling it

TensorRT-LLM has no CLI flag for metrics; these are `TorchLlmArgs` fields set
through the YAML passed to `--extra_llm_api_options`. Enablement is two-level —
the server declares the capability once, and the client asks per request, so
requests that do not ask pay nothing:

```yaml
# extra-llm-api-config.yaml
per_request_spec_decode_stats: true
```

```bash
trtllm-serve <model> --extra_llm_api_options extra-llm-api-config.yaml
```

That server-side field is the entire opt-in: a client sends nothing extra, so
AIPerf discovers the payload by shape exactly as it does for vLLM. It is
deliberately independent of `return_perf_metrics`, which also mounts the
Prometheus endpoint.

### Missing-field and edge cases

- **`num_spec_tokens` is `null` under `draft_len_schedule`**, where the per-step
  draft bound varies by batch size. This is legal and expected: the record's
  field is optional, and the histogram-length cross-check is skipped. The
  record's identity validators still apply in full.
- **PyTorch backend only.** The C++/TRT path populates spec metrics via
  `updateNumTokensPerIteration` and has no per-position vectors, so the field is
  simply absent there.
- **Absent when the request never drafted**, rather than reported as zeros.
  Because TensorRT-LLM never sends a zero-step payload, the adapter treats one
  as malformed and logs a warning, unlike the quiet drop on vLLM.
- **`n > 1`**: because the payload is per-choice, a response carrying more than
  one choice is suppressed client-side — a single per-request record cannot
  attribute request-level `completion_tokens` to one sequence.
- **Tree drafting** (EAGLE3 dynamic-tree, Medusa) works unchanged: the histogram
  counts how many steps produced each output length and encodes no
  parent/child structure.

## The llama.cpp adapter

`LlamaCppSpecDecodeAdapter` reads the top-level `timings` object that llama.cpp
attaches to a completion response. Only two draft counters are used: `draft_n`
(proposed draft tokens) and `draft_n_accepted` (accepted draft tokens). llama.cpp
adds them only once a request has drafted at least one token, so the adapter
recognizes `timings` by the token counts that are always present.

This record is **aggregate-only**. llama.cpp does not publish a per-request
verification-step count; it keeps one internally and exposes it only as the
aggregate Prometheus counter `llamacpp:spec_decode_num_drafts_total`. The
adapter therefore fills:

- `draft_acceptance_rate` = `draft_n_accepted / draft_n`
- `num_accepted_draft_tokens`, `num_draft_tokens`, and `completion_tokens` (when usage is present)
- `engine = "llamacpp"`

and leaves `mean_acceptance_length`, `acceptance_histogram`, `num_spec_steps`,
and `num_spec_tokens` as `None`. Acceptance length is not derived from
`predicted_n`. llama.cpp updates its accepted total before stop-string
truncation, so `predicted_n - draft_n_accepted` does not give the number of
verify steps. A request with `draft_n` of 0 or missing produces no record. A
negative `draft_n` is malformed: it produces no record and logs a warning.

To get acceptance length for llama.cpp, read the aggregate Prometheus counters
(see [Server metrics](../server-metrics/server-metrics-reference.md)). No
acceptance histogram is available on this path.
The `speed-bench-report` server-scrape path computes acceptance length from
`llamacpp:spec_decode_num_accepted_tokens / llamacpp:spec_decode_num_drafts + 1`.
The code reads these unsuffixed names because the Prometheus parser strips the
`_total` suffix from a counter's family name, so the exposed `_total` counters
above match them.

Enable it by starting `llama-server` with a draft model, for example
`llama-server -m <target>.gguf -md <draft>.gguf`. Streaming works with or without
`timings_per_token`. Without it, llama.cpp sends `timings` on the final chunk only.
With it, every chunk carries cumulative values, and AIPerf keeps the last one
(the adapter sets `collapses_cumulative_stream`).

**`n > 1`**: llama.cpp merges all choices of a multi-choice response into the
first result and keeps only that result's `timings`. AIPerf suppresses the record
for any request generating more than one sequence, since the timings cover only
one of them.

## The SGLang adapter

SGLang v0.5.19+ supports `return_spec_tokens_details: true` on OpenAI chat and
completions requests. Add `--extra-inputs return_spec_tokens_details:true` to
`aiperf profile`, or set `benchmark.endpoint.extra.return_spec_tokens_details: true`
in the YAML configuration. The server needs speculative decoding enabled.

The response contains `sglext.spec_tokens_details`. Streaming responses send it
on a separate chunk with empty `choices`, independently of the usage chunk.
AIPerf retains that chunk and reads these fields:

| SGLang field | Record field |
| --- | --- |
| `spec_num_correct_drafts` | `num_accepted_draft_tokens` |
| `spec_num_proposed_drafts` | `num_draft_tokens` |
| `spec_verify_ct` | `num_spec_steps` |
| `spec_correct_drafts_histogram` | `acceptance_histogram`, converted from a dense list to a sparse map |

AIPerf derives acceptance length as `1 + accepted / steps` and acceptance rate
as `accepted / proposed`. SGLang's `spec_accept_length` uses completion tokens,
which include the prefill output token. Copying that average changes the metric.
The response reports no fixed draft bound or ordered per-step arrays, so those
optional record fields remain `None`.

SGLang computes `spec_num_proposed_drafts` as
`spec_verify_ct × (speculative_num_draft_tokens − 1)`. For a chain drafter, this
count equals the draft tokens on the verified path. For a tree drafter
(`--speculative-eagle-topk` above 1), it counts every draft node in the tree. One
step accepts at most `speculative_num_steps` tokens along one path, so the draft
acceptance rate of a tree drafter has a lower maximum. If two drafters have
different shapes, do not compare their draft acceptance rates across engines or
server configurations. Acceptance length does not use this denominator.

Multi-sequence responses contain a list of detail objects. AIPerf excludes that
list because one record cannot attribute request-level usage to one sequence.
A completions request with several prompts and `n=1` returns one object for the
first prompt only. AIPerf also excludes it, because the request generates one
sequence for each prompt. Missing counters, malformed histograms, and
inconsistent totals produce no acceptance record. SGLang v0.5.19 omits the
details when no verify step ran.

Without valid per-request acceptance data, SPEED-Bench uses its existing
`auto` fallback: records, then summary, then server metrics. Keep server scraping
enabled for that fallback. For a category matrix from server metrics, run each
category separately. The legacy SGLang gauge average remains sensitive to idle
scrapes. Use `--source records` to require per-request data without fallback.
