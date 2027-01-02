---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Endpoint Dialect Architecture
---

# Endpoint Dialect Architecture

`aiperf_core::endpoints` owns decoded JSON body construction and decoded JSON response
parsing for every provider dialect. This expands the endpoint half of
[Endpoint and Transport Architecture](rust-transport.md) into what a dialect
actually declares and implements.

The boundary is precise: URL assembly, SSE framing, and cancellation stay
**outside** this crate; dialect-owned authentication headers are exposed through
the `Endpoint` trait because auth is a dialect property, not a transport one.

## 1. What a dialect declares versus what it implements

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
    accTitle: Flowchart for dialect declaration versus implementation
    accDescr: The endpoint descriptor publishes declarative facts to the capability catalog; conditional validation, request formatting, and response parsing stay in factory and prepared-endpoint code, never in descriptor fields.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    DESC["Endpoint descriptor: declarative facts (store)"]:::store
    DESC -->|"declares"| D1["id + aliases; aliases never advertised separately (facts)"]:::src
    DESC -->|"declares"| D2["endpoint_path · streaming_path (facts)"]:::src
    DESC -->|"declares"| D3["supports_streaming · produces_tokens · tokenizes_input (facts)"]:::src
    DESC -->|"declares"| D4["requires_raw_token_ids · token_context_policy (facts)"]:::src
    DESC -->|"declares"| D5["requires_form_data · requires_polling · requires_inline_media (facts)"]:::src
    DESC -->|"declares"| D6["input_modalities · output_modalities (facts)"]:::src
    DESC -->|"declares"| D7["metrics_title · service_kind · description (facts)"]:::src
    DESC -->|"declares"| D8["system-message, cache-bust, and test-only capability flags (facts)"]:::src
    DESC -->|"publishes facts to"| CATALOG["Runner capability catalog (result)"]:::out
    DESC -->|"never encodes conditional behavior; that stays in"| BEH["Endpoint factory and prepared endpoint: conditional validation, request formatting, response parsing (stage)"]:::stage
```

That split is stated in the source and worth respecting. Facts a catalog needs
to advertise live in the descriptor; anything conditional stays in code. The
moment a descriptor field starts encoding "if X then behave like Y", it has
become a badly-typed interpreter.

## 2. The `Endpoint` trait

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
    accTitle: Flowchart for the endpoint dialect contract
    accDescr: A dialect publishes a descriptor, formats payloads and headers, declares its readiness policy, and parses decoded responses; auth is a dialect property and readiness is an exact request or an explicit decline.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    E["Endpoint dialect contract (stage)"]:::stage
    E -->|"publishes"| F1["Descriptor of declarative facts (store)"]:::store
    E -->|"formats one request into"| F2["Body plan for the shared materializer (data)"]:::src
    E -->|"builds"| F3["Request headers; default applies bearer auth (stage)"]:::stage
    E -->|"declares"| F4["Readiness policy; default declines probing (stage)"]:::stage
    E -->|"parses a decoded JSON response into"| F5["Parsed response data (data)"]:::src

    F3 -->|"resolves"| AUTH{"Auth scheme (decision)"}
    AUTH -->|"OpenAI-compatible dialects"| BEARER["Authorization: Bearer credential (result)"]:::out
    AUTH -->|"Anthropic Messages dialect"| XKEY["x-api-key credential (result)"]:::out

    F4 -->|"exact request"| PROBE["Readiness probe on the ordinary transport path (result)"]:::out
    F4 -->|"explicit decline"| DECLINE["Probing declined; orchestration never substitutes a chat payload (result)"]:::out
```

The readiness rule prevents a specific failure: probing an embeddings or ASR
endpoint with a chat body would either 400 or, worse, succeed against a
permissive server and report readiness for a path that was never exercised.
Declining is a valid answer; guessing is not.

The bearer default yields to an explicit auth mechanism: with SigV4 configured,
the signer owns the `Authorization` header and an authored API key must not
preempt it on any request path.

`endpoint.readiness_path` in Config v2 overrides a dialect policy with an
origin-relative GET, for servers whose health surface is unrelated to their
inference API.

## 3. Registered dialects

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
    accTitle: Flowchart for the registered endpoint dialects
    accDescr: The built-in catalog registers 47 dialect IDs across provider families; KServe, Riva, Ollama, and the engine-native generate dialects are protocol-v2-only, and their gRPC variants dispatch through the runtime-owned gRPC sink.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    CATALOG["Built-in endpoint catalog: 47 registered dialect IDs (store)"]:::store

    CATALOG -->|"registers"| OPENAI["OpenAI-compatible family: chat (alias chat_completions) · completions · responses · realtime (WebSocket) · embeddings · chat_embeddings · audio_transcription · image_generation · image_edit · video_generation (dialects)"]:::stage
    CATALOG -->|"registers"| OTHER["Other provider families: messages (Anthropic) · nim_embeddings · image_retrieval · nim_rankings · cohere_rankings · hf_tei_rankings · huggingface_generate · solido_rag (dialects)"]:::stage
    CATALOG -->|"registers"| TEMPLATE["Authoring-driven bodies: template · raw (dialects)"]:::stage
    CATALOG -->|"registers, protocol-v2 only"| OLLAMA["Ollama family: ollama_chat · ollama_generate · ollama_embeddings · ollama_embed (dialects)"]:::stage
    CATALOG -->|"registers, protocol-v2 only"| ENGINE["Engine-native generate: vllm_generate (alias vllm_token_generate) · vllm_grpc_generate · sglang_generate · sglang_runtime_v1_generate · sglang_runtime_v1_text_generate (dialects)"]:::stage
    CATALOG -->|"registers, protocol-v2 only"| KSERVE["KServe HTTP and inference protocol: kserve_chat · kserve_completions · kserve_embeddings · kserve_v1_predict · kserve_v2_infer · kserve_v2_embeddings · kserve_v2_rankings · kserve_v2_vlm · kserve_v2_images (dialects)"]:::stage
    CATALOG -->|"registers, protocol-v2 only"| RIVA["Riva ASR / TTS / NLP: riva_asr · riva_tts · riva_analyze_entities · riva_analyze_intent · riva_natural_query · riva_punctuate_text · riva_text_classify · riva_token_classify · riva_transform_text (dialects)"]:::stage

    KSERVE -->|"gRPC variants dispatch through"| GRPC["Runtime-owned gRPC transport sink (stage)"]:::stage
    RIVA -->|"protobuf RPCs dispatch through"| GRPC
    ENGINE -->|"gRPC generate variants dispatch through"| GRPC
```

Dialects marked protocol-v2-only deliberately omit the protocol-v1
compatibility hook, so they are selectable only through the prepared-profile
path used by runner protocol v2. KServe and Riva resolve a prepared endpoint
whose body plan closes over the run's segment arena — the same constraint that
keeps dialect binding out of the wire crates. Their protobuf message
conversion lives with the dialect; the gRPC transport sink lives in the
runtime. SageMaker is not a dialect: it is a SigV4 auth mechanism plus
eventstream framing overlaid on any dialect, selected with
`--sagemaker-endpoint-name` and `--aws-region`.

Two modules in this crate are not dialects at all: the chat SSE chunk codec is
the typed streaming decoder the chat dialect parses with, and the
speculative-decoding module is canonical stats normalization shared by the
dialects that emit those payloads.

## 4. Token context policy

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
    accTitle: Flowchart for token context policy selection
    accDescr: The descriptor's token context policy is read at dataset-build time and selects the default conversation context mode, so formatters receive typed token IDs and never re-parse JSON on the dispatch path.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    TCP{"token_context_policy (descriptor fact)"}
    TCP -->|"none"| N["No token-native context policy (policy)"]:::stage
    TCP -->|"independent"| I["Each request carries one independent authored token array (policy)"]:::stage
    TCP -->|"cumulative_captured"| C["Each request replays authored IDs plus captured assistant token IDs (policy)"]:::stage

    N -->|"keeps"| M0["Composition's default context mode (stage)"]:::stage
    I -->|"sets the default context mode to"| M1["message_array_with_responses (stage)"]:::stage
    C -->|"sets the default context mode to"| M2["deltas_without_responses (stage)"]:::stage

    RAW["requires_raw_token_ids (descriptor fact)"]:::store -->|"consumed during"| VAL["Dataset composition and validation (stage)"]:::stage
    VAL -->|"hands typed token IDs to"| TYPED["Request formatters; no JSON re-parse on the dispatch path (stage)"]:::stage
```

The policy is read at dataset-build time and selects the default conversation
context mode (an authored context mode still takes precedence) — see
[Dataset Pipeline Architecture](rust-dataset-pipeline.md). Doing it there
rather than at dispatch is what lets the formatter receive typed ids: the
validation already happened.

## 5. Two descriptor-derived behaviors worth knowing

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
    accTitle: Flowchart for descriptor-derived system-message and cache-bust behavior
    accDescr: The system-message capability gates hoisting a leading authored system turn into the conversation-level prompt; the cache-bust capability permits cache-busting request mutation, and both are exact allow-lists.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    CSM["System-message capability (descriptor flag)"]:::store
    CSM -->|"true for exactly: chat · chat_embeddings · responses · messages · kserve_chat · sglang_runtime_v1_text_generate · vllm_grpc_generate"| HOIST["Dataset composition hoists a leading authored system turn into the conversation-level prompt (stage)"]:::stage
    HOIST -->|"carries it on the wire as"| WIRESYS["conversation.system (wire field)"]:::out
    CSM -->|"false for every other dialect"| LEFT["System turn stays in place instead of being silently dropped (result)"]:::out

    SCB["Cache-bust capability (descriptor flag)"]:::store
    SCB -->|"true for exactly: chat · responses · messages · kserve_chat"| BUST["Cache-busting request mutation is permitted (stage)"]:::stage
```

Both are descriptor fields (`consumes_system_message`, `supports_cache_bust`),
excluded from catalog serialization, that the
registry projects into option capabilities: `dataset.system_prompt` requires
the system-message capability and `dataset.cache_bust` requires the cache-bust
capability, so an unsupported combination fails at run validation. The
system-message rule is the one that bites: hoisting unconditionally would make
a system prompt vanish on endpoints that never emit `conversation.system`.

## 6. System prompt acceptance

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
    accTitle: Flowchart for system prompt acceptance
    accDescr: A system prompt is accepted only by dialects that carry a conversation-level system message; every other dialect fails run validation before dataset construction.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    SP["--system-prompt (exact) XOR --system-prompt-file (no-follow read) (input)"]:::src -->|"feeds"| ACCEPT{"Dialect consumes a system message? (decision)"}
    ACCEPT -->|"chat · chat_embeddings · responses · messages · kserve_chat · sglang_runtime_v1_text_generate · vllm_grpc_generate"| OK["Accepted (result)"]:::out
    ACCEPT -->|"any other dialect"| FAIL["Run validation fails before dataset construction (result)"]:::out
    OK -->|"additive to"| ADD["Synthetic user ISL (stage)"]:::stage
    ADD -->|"participates in"| PREFIX["Prefix-dependent segment identity (store)"]:::store
```

Failing before dataset construction rather than at dispatch means a
misconfiguration costs a second, not a run.

## 7. Extraction and metrics contributions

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
    accTitle: Flowchart for response extraction and metrics contributions
    accDescr: Extraction yields output content, a verbatim provider usage object, and endpoint-specific metric observations; endpoint usage is authoritative for visible token counts only when endpoint.use_server_token_count is set.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    RESP["Decoded response (input)"]:::src -->|"feeds"| EXT["Dialect response extraction (stage)"]:::stage
    EXT -->|"yields"| X1["Output text and content (data)"]:::src
    EXT -->|"captures verbatim; absent fields stay absent"| X2["Provider usage object (data)"]:::src
    EXT -->|"emits"| X3["Endpoint-specific metric observations (data)"]:::src
    X2 -->|"feeds"| TOK{"endpoint.use_server_token_count? (decision)"}
    TOK -->|"no (default)"| CLIENT["Visible token counts come from client tokenization (result)"]:::out
    TOK -->|"yes"| SERVER["Endpoint usage is authoritative for visible counts (result)"]:::out

    RAWB["Verbatim raw_payload / inputs_json bodies (input)"]:::src -->|"stay"| OPAQUE["Opaque: composed input tokens stay absent unless the dialect requires authored raw token IDs (store)"]:::store
```

Capturing `usage` verbatim with absent fields absent is what keeps the report
honest about what the server actually said, separate from what AIPerf counted.

## Code evidence

- Crate boundary and dialect scope: the core crate's endpoint module.
- Endpoint trait, default bearer auth with explicit-auth suppression, and the
  readiness rule: the core crate's endpoint contract.
- Descriptor fields and the anti-metadata-language note: the core crate's
  endpoint descriptor metadata.
- Token context policy: the core crate's endpoint metadata; default
  context-mode selection: the engine's dataset-build phase; mode definitions:
  the workloads crate's dataset model.
- Derived behavior flags, capability projection, and option constraints: the
  core crate's endpoint metadata.
- Dialect registrations (`register_endpoint!` declarations): the core crate's
  endpoint modules for OpenAI, Anthropic, NIM, Ollama, the rankings dialects,
  the Hugging Face generate, Solido RAG, template, and raw dialects, the vLLM
  and SGLang generate families, KServe, and Riva.
- Protocol-v2-only marking (`compatibility = none`): for example the KServe
  chat and Riva ASR dialects; the KServe and Riva module docs state the
  open-registry, protocol-v2-only contract.
- Chat SSE chunk codec (not a dialect): the core crate's chat-chunk module;
  speculative-decoding stats normalization (not a dialect): the core crate's
  spec-decode module.
- SageMaker as SigV4 auth overlay: the core crate's endpoint config and the
  aiperf crate's SageMaker end-to-end test.
- Endpoint factory trait, readiness-path override, registry and preparation,
  and the worker-local prepared table: the core crate's endpoint registry.
- Parsed response with verbatim provider usage: the core crate's exchange
  module; token-count authority: the engine's centralized phase.
- System prompt CLI conflict and no-follow file read: the workloads crate's
  canonical dataset options and the aiperf crate's CLI profile parsing.
- Extraction: the core crate's endpoint extraction module.
