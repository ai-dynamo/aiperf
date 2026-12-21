---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Tokenizer Architecture
---

# Tokenizer Architecture

`aiperf_core::tokenizers` is one contract trait with three implementations that
are always compiled. It is small, but it decides token counts — which are the
denominator of nearly every metric AIPerf reports — so its contracts are worth
stating precisely.

With every Cargo feature disabled the crate still compiles the tiktoken,
local `tokenizer.json`, and server-side implementations, and still depends on
the `aiperf_core::model::exchange` vocabulary. The server-side implementation
uses the in-crate `aiperf_core::clock` and `aiperf_core::transport_http_wire`
modules for the shared HTTP client. The only tokenizer feature is
`hub-download`, which adds the Hugging Face Hub downloader; it is not required
by any of the three backends.

## 1. The `TextTokenizer` contract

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
    accTitle: Flowchart for the tokenizer capability contract
    accDescr: One contract groups encoding, decoding, vocabulary introspection, and chat-template accounting; every optional answer is an explicit capability signal, never a failure.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    CONTRACT["Tokenizer contract: one handle shared across threads (stage)"]:::stage
    CONTRACT -->|"encode never adds special tokens; batches stay ordered; an empty batch never calls a backend"| ENCODE["Encoding and ordered batch encoding (stage)"]:::stage
    CONTRACT -->|"decode keeps explicit special tokens; the lossy variant replaces invalid UTF-8"| DECODE["Strict and lossy decoding (stage)"]:::stage
    CONTRACT -->|"answers boundary tokens, vocabulary size, and samplable id domains"| VOCAB["Vocabulary introspection (stage)"]:::stage
    CONTRACT -->|"renders and counts chat messages when the backend owns a template"| TEMPLATE["Chat-template accounting (stage)"]:::stage
    ENCODE -->|"declared defaults: zero specials added; a count is the encoded length"| DEFAULTS["Declared defaults (result)"]:::out
    VOCAB -->|"an unknown answer narrows the caller: no template, no vocabulary size, no filtered id domain"| ANSWERS["Explicit capability answers (result)"]:::out
    TEMPLATE -->|"an unavailable template sends callers to the bare-text path"| ANSWERS
```

Several of these defaults encode real decisions:

- **`encode` never adds special tokens**, so `num_special_tokens_to_add`
  defaults to zero for native encoders. A server-side tokenizer that *does* add
  them reports the count, and callers adjust rather than double-counting.
- **`apply_chat_template` returning `None`** means chat-template accounting is
  unavailable and callers must use the bare-text path. It is an explicit
  capability answer, not a failure.
- **`vocab_size` returning `None`** makes raw prompt generation select a known
  non-EOS corpus token instead of sampling an id range.

## 2. Why `decode_lossy` exists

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
    accTitle: Flowchart for lossy decode matching Python AIPerf
    accDescr: A corpus window can begin or end mid-codepoint; because Python AIPerf's tiktoken replaces invalid UTF-8 with U+FFFD by default, recorded-content reconstruction must do the same to stay byte-identical.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    BPE["Byte-level BPE token stream (input)"]:::src -->|"a corpus window sampled at an arbitrary byte offset"| WINDOW["Window can begin or end mid-codepoint (stage)"]:::stage
    WINDOW -->|"bytes are not valid UTF-8"| ORACLE["Python AIPerf's tiktoken replaces invalid sequences with U+FFFD by default (external behavior)"]:::src
    ORACLE -->|"recorded content must reconstruct byte-identically"| LOSSY["Native lossy decode: U+FFFD instead of failure (result)"]:::out
    LOSSY -.->|"defers when strict decode is already lossy"| STRICT["Strict decode fallback (stage)"]:::stage
```

This is a compatibility requirement, not a robustness nicety. A strict decode would
fail where Python produced `U+FFFD`, and the reconstructed corpus content would
diverge.

## 3. Three implementations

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
    accTitle: Flowchart for tokenizer backend selection and the optional Hub downloader
    accDescr: Three tokenizer backends are always compiled and a Hub downloader sits behind the optional hub-download feature; the Hugging Face backend parses its tokenizer file once and answers everything from that single load.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    FLAGS["Cargo features and backend selection (input)"]:::src -->|"select the backend"| PICK{"Tokenizer backend selection (decision)"}
    PICK -->|"tiktoken"| TIKTOKEN["Built-in and local-file tiktoken: the only backend graph-only consumers need (backend)"]:::stage
    PICK -->|"huggingface"| HF["Local Hugging Face tokenizer.json (backend)"]:::stage
    PICK -->|"server"| SERVER["Server-side tokenize and detokenize (backend)"]:::stage
    PICK -->|"hub-download"| HUB["Hub tokenizer-file downloader (stage)"]:::stage
    HUB -->|"fetches tokenizer files for"| HF

    HF -->|"encodes and decodes through the Dynamo tokenizer wrapper over the Hugging Face tokenizers library"| FAST["Token ids byte-identical to a direct library load (result)"]:::out
    HF -->|"renders chat templates with minijinja over tokenizer_config.json"| TEMPLATE["Chat-template rendering (stage)"]:::stage
    HF -->|"parses the tokenizer file once and captures base vocabulary size, decoder family, and special tokens before the wrapper takes ownership"| ONCE["Single load at construction, nothing re-parsed per call (result)"]:::out
```

The HF implementation parses its tokenizer file exactly once on purpose:
encoding, decoding, and chat templating run through the dynamo wrappers, but
base vocabulary size, decoder family, and special-token facts are captured from
that single load before the wrapper takes ownership, so nothing re-parses the
file per call.

## 4. Server-side tokenization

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
    accTitle: Flowchart for server-side tokenization over shared control-plane HTTP
    accDescr: A vocabulary that only the server has is reached through POST /tokenize and /detokenize on the same clock-injected, proxy-free control-plane HTTP client every other control-plane caller uses.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    NEED["Server vocabulary not available locally (input)"]:::src -->|"requires server-side tokenization"| BACKEND["Server-side tokenizer backend (stage)"]:::stage
    BACKEND -->|"POST /tokenize: ids for each segment"| HTTP["Shared native control-plane HTTP transport (stage)"]:::stage
    BACKEND -->|"POST /detokenize: text from ids where a decode is required"| HTTP
    HTTP -->|"is the same clock-injected client the dataset and Hub loader and the server-metrics scraper use"| DEADLINES["Clock-enforced connect and request deadlines (stage)"]:::stage
    HTTP -->|"inherits direct, proxy-free connections: loopback benchmarking never routes through an ambient proxy"| POLICY["Proxy and TLS policy inheritance (result)"]:::out
```

Using the shared control-plane client rather than a bespoke one means the
tokenizer inherits the project's proxy and TLS policy automatically. That is the
same rule as everywhere else in AIPerf: loopback traffic must never take an
ambient proxy.

## 5. Where token counts become metrics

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
    accTitle: Flowchart for token counts becoming metrics
    accDescr: Visible counts are client-tokenized by default while endpoint usage fields stay verbatim as their own metric family; opting into server token counts makes usage authoritative for visible counts without erasing the client view.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    COMPOSE["Dataset composition (stage)"]:::stage -->|"counts input tokens"| INPUTLENGTH["Input sequence length metric (result)"]:::out
    RESPONSE["Response text (input)"]:::src -->|"sends response text"| COUNT["Client tokenization (stage)"]:::stage -->|"counts output tokens"| OUTPUTLENGTH["Output sequence length metric (result)"]:::out

    USAGE["Endpoint usage fields, captured verbatim (input)"]:::src -->|"populate usage_* metrics verbatim"| USAGEMETRICS["usage_* metric family: absent fields stay absent (result)"]:::out
    USAGE -->|"opts into server counts"| SERVERFLAG{"use_server_token_count (decision)"}
    SERVERFLAG -->|"false (default)"| CLIENTVIEW["Visible counts stay client-tokenized (result)"]:::out
    SERVERFLAG -->|"true"| SERVERVIEW["Server usage becomes authoritative for visible counts (result)"]:::out

    RAWBODY["Verbatim raw_payload / inputs_json bodies (input)"]:::src -->|"keep composed input tokens absent"| NOINPUT["Composed input tokens stay absent unless the endpoint requires authored raw token ids (result)"]:::out
```

Keeping `usage_*` and the visible counts separate is what allows a run to report
both what the server claimed and what AIPerf measured, and to disagree visibly
rather than silently.

## 6. Choosing a tokenizer for a reproducible run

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
    accTitle: Flowchart for choosing a tokenizer for a reproducible run
    accDescr: Pin the tokenizer id and its revision and prefer a local tokenizer file; server-side tokenization is reproducible only while the server's vocabulary stays stable.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    PIN["Pin the tokenizer id (stage)"]:::stage -->|"identifies the tokenizer"| REVISION["Pin its revision when loading from the Hub (stage)"]:::stage
    REVISION -->|"fixes the exact bytes"| LOCAL["Prefer a local tokenizer.json for full offline reproducibility (stage)"]:::stage
    LOCAL -->|"trades reproducibility for fidelity"| REMOTE["Server-side tokenization ties results to the server's current vocabulary: reproducible only while that vocabulary is stable (result)"]:::out
```

Server-side tokenization trades reproducibility for fidelity: it is exactly right
when you need the server's own vocabulary, and it is a moving target if the
server is upgraded between runs. See
[Determinism and Reproducibility](rust-determinism.md).

## Code evidence

The trait and its defaults, the tiktoken, Hugging Face, and server-side
backends, the optional Hub downloader, and the shared error vocabulary live in
the `aiperf_core::tokenizers` modules and the `aiperf_core::model::exchange`
vocabulary they build on; the Hugging Face backend captures its base vocabulary
size, decoder family, and special tokens once at construction.
