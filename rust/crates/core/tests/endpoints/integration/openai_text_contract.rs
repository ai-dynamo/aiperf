// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Differential OpenAI text vectors captured from ai-dynamo/aiperf at
//! the pinned revision by the real-oracle generator (pinned ai-dynamo/aiperf @ 62510dc2b).
//! The separate tool-call name replay fixture contains two vectors whose
//! oracle expectations were verified against the same pinned
//! `ChatEndpoint.build_assistant_turn` implementation.

use aiperf_core::endpoints::chat_chunk::ChatChunk;
use aiperf_core::endpoints::models::{Media, Turn};
use aiperf_core::endpoints::{EndpointRegistry, PreparedRequest, RawEndpointConfig};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint_models::ParsedResponse;
use aiperf_core::model::exchange::endpoint_models::RequestRecord;
use aiperf_core::model::exchange::endpoint_models::ResponseData;
use aiperf_core::model::exchange::endpoint_models::ServerResponse;
use aiperf_core::registry::EndpointId;
use serde::Deserialize;
use serde_json::{Map, Value, json};

#[test]
fn openai_readiness_uses_dialect_payload_authored_path_and_models_probe() {
    use aiperf_core::model::exchange::headers::HeaderList;

    use aiperf_core::endpoints::{ReadinessMethod, ReadinessPolicy, ReadinessSuccess};

    let registry = EndpointRegistry::builtin().unwrap();
    for (id, default_path, body) in [
        (
            "chat",
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "Lo"}], "max_tokens": 1, "model": "fixture-model"}),
        ),
        (
            "completions",
            "/v1/completions",
            json!({"prompt": "Lo", "max_tokens": 1, "model": "fixture-model"}),
        ),
        (
            "embeddings",
            "/v1/embeddings",
            json!({"input": "Lo", "model": "fixture-model"}),
        ),
    ] {
        for path in [None, Some("/q8-custom")] {
            for mode in ["inference", "both", "models"] {
                let endpoint = registry
                    .prepare(
                        &EndpointId::new(id).unwrap(),
                        RawEndpointConfig {
                            urls: vec!["http://localhost:8000".into()],
                            path: path.map(str::to_owned),
                            wait_for_model_mode: mode.into(),
                            api_key: Some("fixture-key".into()),
                            headers: HeaderList::from([("x-route", "blue")]),
                            // Benchmark extras must not replace the canned probe.
                            extra: Some(Map::from_iter([
                                ("model".into(), json!("not-probed")),
                                ("stream".into(), json!(true)),
                            ])),
                            ..Default::default()
                        },
                    )
                    .unwrap();
                let requests = match endpoint.readiness_policy("fixture-model").unwrap() {
                    ReadinessPolicy::Request(request) => vec![request],
                    ReadinessPolicy::Requests(requests) => requests,
                    policy => panic!("unexpected {id} readiness policy: {policy:?}"),
                };
                assert_eq!(requests.len(), if mode == "both" { 2 } else { 1 });
                for request in &requests {
                    assert_eq!(request.headers["Authorization"], "Bearer fixture-key");
                    assert_eq!(request.headers["x-route"], "blue");
                }
                if mode != "inference" {
                    let models = &requests[0];
                    assert_eq!(models.path, "/v1/models");
                    assert_eq!(models.method, ReadinessMethod::Get);
                    assert_eq!(models.body, None);
                    assert_eq!(
                        models.success,
                        ReadinessSuccess::ModelListed("fixture-model".into())
                    );
                }
                if mode != "models" {
                    let inference = requests.last().unwrap();
                    assert_eq!(inference.path, path.unwrap_or(default_path));
                    assert_eq!(inference.method, ReadinessMethod::Post);
                    assert_eq!(inference.success, ReadinessSuccess::NonServerError);
                    assert_eq!(inference.body.as_ref(), Some(&body));
                }
            }
        }
    }
}

#[test]
fn dialects_without_a_dedicated_probe_declare_the_chat_liveness_fallback() {
    use aiperf_core::model::exchange::headers::HeaderList;

    use aiperf_core::endpoints::{ReadinessMethod, ReadinessPolicy, ReadinessSuccess};

    let registry = EndpointRegistry::builtin().unwrap();
    for id in [
        "nim_embeddings",
        "chat_embeddings",
        "nim_rankings",
        "cohere_rankings",
        "hf_tei_rankings",
    ] {
        for path in [None, Some("/q8-custom")] {
            for mode in ["inference", "both", "models"] {
                let endpoint = registry
                    .prepare(
                        &EndpointId::new(id).unwrap(),
                        RawEndpointConfig {
                            urls: vec!["http://localhost:8000".into()],
                            path: path.map(str::to_owned),
                            wait_for_model_mode: mode.into(),
                            api_key: Some("fixture-key".into()),
                            headers: HeaderList::from([("x-route", "blue")]),
                            // Benchmark extras must not replace the canned probe.
                            extra: Some(Map::from_iter([
                                ("model".into(), json!("not-probed")),
                                ("stream".into(), json!(true)),
                            ])),
                            ..Default::default()
                        },
                    )
                    .unwrap();
                let requests = match endpoint.readiness_policy("fixture-model").unwrap() {
                    ReadinessPolicy::Request(request) => vec![request],
                    ReadinessPolicy::Requests(requests) => requests,
                    policy => panic!("unexpected {id} readiness policy: {policy:?}"),
                };
                assert_eq!(requests.len(), if mode == "both" { 2 } else { 1 });
                for request in &requests {
                    assert_eq!(request.headers["Authorization"], "Bearer fixture-key");
                    assert_eq!(request.headers["x-route"], "blue");
                }
                if mode != "inference" {
                    let models = &requests[0];
                    assert_eq!(models.path, "/v1/models");
                    assert_eq!(models.method, ReadinessMethod::Get);
                    assert_eq!(models.body, None);
                    assert_eq!(
                        models.success,
                        ReadinessSuccess::ModelListed("fixture-model".into())
                    );
                }
                if mode != "models" {
                    // The oracle has no dedicated template for these endpoint
                    // types, so it warns and probes the chat dialect instead.
                    let inference = requests.last().unwrap();
                    assert_eq!(inference.path, path.unwrap_or("/v1/chat/completions"));
                    assert_eq!(inference.method, ReadinessMethod::Post);
                    assert_eq!(inference.success, ReadinessSuccess::NonServerError);
                    assert_eq!(
                        inference.body.as_ref(),
                        Some(&json!({
                            "messages": [{"role": "user", "content": "Lo"}],
                            "max_tokens": 1,
                            "model": "fixture-model",
                        }))
                    );
                }
            }
        }
    }
}

#[test]
fn remaining_fallback_dialects_declare_chat_liveness_and_messages_its_own_probe() {
    use aiperf_core::model::exchange::headers::HeaderList;

    use aiperf_core::endpoints::{ReadinessMethod, ReadinessPolicy, ReadinessSuccess};

    let registry = EndpointRegistry::builtin().unwrap();
    let prepare = |id: &str, path: Option<&str>, mode: &str| {
        registry
            .prepare(
                &EndpointId::new(id).unwrap(),
                RawEndpointConfig {
                    urls: vec!["http://localhost:8000".into()],
                    path: path.map(str::to_owned),
                    wait_for_model_mode: mode.into(),
                    api_key: Some("fixture-key".into()),
                    headers: HeaderList::from([("x-route", "blue")]),
                    // Benchmark extras must not replace the canned probe.
                    extra: Some(Map::from_iter([
                        ("model".into(), json!("not-probed")),
                        ("stream".into(), json!(true)),
                    ])),
                    ..Default::default()
                },
            )
            .unwrap()
    };

    // The oracle has no canned template for these endpoint types, so it warns
    // and probes the chat dialect instead of refusing the run.
    for id in [
        "responses",
        "image_generation",
        "image_edit",
        "video_generation",
        "audio_transcription",
        "huggingface_generate",
        "image_retrieval",
        "solido_rag",
    ] {
        for path in [None, Some("/q8-custom")] {
            for mode in ["inference", "both", "models"] {
                let endpoint = prepare(id, path, mode);
                let requests = match endpoint.readiness_policy("fixture-model").unwrap() {
                    ReadinessPolicy::Request(request) => vec![request],
                    ReadinessPolicy::Requests(requests) => requests,
                    policy => panic!("unexpected {id} readiness policy: {policy:?}"),
                };
                assert_eq!(requests.len(), if mode == "both" { 2 } else { 1 });
                for request in &requests {
                    assert_eq!(request.headers["Authorization"], "Bearer fixture-key");
                    assert_eq!(request.headers["x-route"], "blue");
                }
                if mode != "inference" {
                    let models = &requests[0];
                    assert_eq!(models.path, "/v1/models");
                    assert_eq!(models.method, ReadinessMethod::Get);
                    assert_eq!(models.body, None);
                    assert_eq!(
                        models.success,
                        ReadinessSuccess::ModelListed("fixture-model".into())
                    );
                }
                if mode != "models" {
                    let inference = requests.last().unwrap();
                    assert_eq!(inference.path, path.unwrap_or("/v1/chat/completions"));
                    assert_eq!(inference.method, ReadinessMethod::Post);
                    assert_eq!(inference.success, ReadinessSuccess::NonServerError);
                    assert_eq!(
                        inference.body.as_ref(),
                        Some(&json!({
                            "messages": [{"role": "user", "content": "Lo"}],
                            "max_tokens": 1,
                            "model": "fixture-model",
                        }))
                    );
                }
            }
        }
    }

    // `messages` is different: the oracle HAS a dedicated template for this
    // endpoint type, so it probes its own route with Anthropic auth.
    for path in [None, Some("/q8-custom")] {
        for mode in ["inference", "both", "models"] {
            let endpoint = prepare("messages", path, mode);
            let requests = match endpoint.readiness_policy("fixture-model").unwrap() {
                ReadinessPolicy::Request(request) => vec![request],
                ReadinessPolicy::Requests(requests) => requests,
                policy => panic!("unexpected messages readiness policy: {policy:?}"),
            };
            assert_eq!(requests.len(), if mode == "both" { 2 } else { 1 });
            for request in &requests {
                assert_eq!(request.headers["x-api-key"], "fixture-key");
                assert_eq!(request.headers["anthropic-version"], "2023-06-01");
                assert_eq!(request.headers["x-route"], "blue");
                assert!(!request.headers.contains_key("Authorization"));
            }
            if mode != "models" {
                let inference = requests.last().unwrap();
                assert_eq!(inference.path, path.unwrap_or("/v1/messages"));
                assert_eq!(inference.method, ReadinessMethod::Post);
                assert_eq!(inference.success, ReadinessSuccess::NonServerError);
                assert_eq!(
                    inference.body.as_ref(),
                    Some(&json!({
                        "messages": [{"role": "user", "content": "Lo"}],
                        "max_tokens": 1,
                        "model": "fixture-model",
                    }))
                );
            }
        }
    }
}

const PIN: &str = "62510dc2b2d86a2d7a07be1a4eacdefb03369f89";
const FIXTURE: &str = include_str!("../fixtures/openai_text_contract.json");
const NAME_REPLAY_FIXTURE: &str =
    include_str!("../fixtures/chat_tool_call_name_replay_oracle_62510dc2b.json");
const DIVERGENCES: &[&str] = &[
    // The native expectation merges the
    // prompt into an authored leading `system` item instead of shipping
    // `instructions` beside it.
    "responses-raw-history-tools",
    "embeddings-nonnumeric-vector",
    "chat_embeddings-vectors",
    "chat_embeddings-null-skipped",
    "chat_embeddings-null-only",
    "chat_embeddings-empty-vector",
    "chat_embeddings-empty-string-vector",
    "chat_embeddings-mixed-vector-representations",
    "chat_embeddings-root-batch-string-member",
    "chat_embeddings-root-batch-empty-member",
    "responses-full-reasoning-content",
    "responses-full-reasoning-content-summary",
    "image_edit-mask-turn-descriptor",
    "image_edit-mask-config-descriptor",
    "image_edit-mask-non-descriptor",
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Corpus {
    version: u32,
    native_expectations_kind: String,
    oracle: Oracle,
    observables: Vec<String>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Oracle {
    repo: String,
    revision: String,
    runner: String,
    runtime: Value,
    source_tree_sha256: String,
    source_sha256: Map<String, Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    name: String,
    endpoint: String,
    operation: String,
    input: Input,
    expect: Value,
    native: Option<Native>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Native {
    reference: String,
    expect: Value,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Input {
    config: Config,
    phase: Option<String>,
    turns: Vec<TurnSpec>,
    system_message: Option<String>,
    user_context_message: Option<String>,
    wire: String,
    responses: Vec<Value>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Config {
    streaming: bool,
    use_server_token_count: bool,
    per_chunk_usage: bool,
    use_legacy_max_tokens: bool,
    extra: Map<String, Value>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct TurnSpec {
    texts: Vec<String>,
    images: Vec<String>,
    model: Option<String>,
    max_tokens: Option<u32>,
    raw_messages: Option<Vec<Value>>,
    raw_tools: Option<Vec<Value>>,
    extra_body: Option<Map<String, Value>>,
}

fn normalized(parsed: Option<ParsedResponse>) -> Value {
    parsed.map_or(
        Value::Null,
        |parsed| json!({"perf_ns": parsed.perf_ns, "data": parsed.data, "usage": parsed.usage}),
    )
}

fn response(wire: &str, perf_ns: u64) -> ServerResponse {
    ServerResponse {
        perf_ns,
        json: serde_json::from_str(wire).ok(),
        raw: Some(wire.to_owned()),
    }
}

fn run_case(registry: &EndpointRegistry, case: &Case) -> Result<Value, String> {
    let config = &case.input.config;
    let endpoint = registry
        .prepare(
            &EndpointId::new(&case.endpoint).unwrap(),
            RawEndpointConfig {
                urls: vec!["http://localhost:8000".into()],
                streaming: config.streaming,
                use_server_token_count: config.use_server_token_count,
                per_chunk_usage: config.per_chunk_usage,
                use_legacy_max_tokens: config.use_legacy_max_tokens,
                extra: (!config.extra.is_empty()).then(|| config.extra.clone()),
                ..Default::default()
            },
        )
        .map_err(|error| error.to_string())?;
    match case.operation.as_str() {
        "request" => {
            let turns: Vec<_> = case
                .input
                .turns
                .iter()
                .map(|turn| Turn {
                    texts: if turn.texts.is_empty() {
                        Vec::new()
                    } else {
                        vec![Media::new(turn.texts.clone())]
                    },
                    images: if turn.images.is_empty() {
                        Vec::new()
                    } else {
                        vec![Media::new(turn.images.clone())]
                    },
                    model: turn.model.clone(),
                    max_tokens: turn.max_tokens,
                    raw_messages: turn.raw_messages.clone(),
                    raw_tools: turn.raw_tools.clone(),
                    extra_body: turn.extra_body.clone(),
                    ..Default::default()
                })
                .collect();
            let before = turns.clone();
            let request = PreparedRequest::new(
                "fixture-model",
                &turns,
                case.input.system_message.as_deref().map(Into::into),
                case.input.user_context_message.as_deref(),
                match case.input.phase.as_deref() {
                    Some("warmup") => CreditPhase::Warmup,
                    None | Some("profiling") => CreditPhase::Profiling,
                    Some(phase) => panic!("unexpected corpus phase {phase}"),
                },
                Some("fixture-request"),
                Some("fixture-session"),
                Some("fixture-conversation"),
            );
            let wire = endpoint
                .format_payload(&request)
                .map_err(|error| error.to_string())?
                .materialize_standalone()
                .map_err(|error| error.to_string())?;
            let repeated = endpoint
                .format_payload(&request)
                .map_err(|error| error.to_string())?
                .materialize_standalone()
                .map_err(|error| error.to_string())?;
            assert_eq!(wire, repeated, "{} repeat dispatch", case.name);
            assert_eq!(turns, before, "{} input mutation", case.name);
            Ok(json!({"status": "ok", "wire": String::from_utf8(wire.to_vec()).unwrap()}))
        }
        "parse" => {
            let parsed = endpoint
                .parse_response(&response(&case.input.wire, 100))
                .map_err(|error| error.to_string())?;
            if case.endpoint == "chat"
                && let Ok(chunk) = serde_json::from_str::<ChatChunk>(&case.input.wire)
                && chunk.object.as_deref() == Some("chat.completion.chunk")
            {
                let typed = chunk.into_stream_response_data(false);
                let generic = parsed.as_ref().and_then(|parsed| parsed.data.clone());
                if typed != generic {
                    return Err(format!(
                        "typed/generic decode differs: {typed:?} / {generic:?}"
                    ));
                }
            }
            Ok(json!({"status": "ok", "parsed": normalized(parsed)}))
        }
        "replay" => {
            let record = RequestRecord {
                responses: case
                    .input
                    .responses
                    .iter()
                    .enumerate()
                    .map(|(i, value)| ServerResponse::from_json(100 + i as u64, value.clone()))
                    .collect(),
            };
            let turn = endpoint
                .build_assistant_turn(&record)
                .map_err(|error| error.to_string())?;
            Ok(json!({"status": "ok", "raw_messages": turn.and_then(|turn| turn.raw_messages)}))
        }
        "record" => {
            let record = RequestRecord {
                responses: case
                    .input
                    .responses
                    .iter()
                    .enumerate()
                    .map(|(i, value)| ServerResponse::from_json(100 + i as u64, value.clone()))
                    .collect(),
            };
            let parsed = endpoint
                .extract_response_data(&record)
                .map_err(|error| error.to_string())?;
            Ok(
                json!({"status": "ok", "parsed": parsed.into_iter().map(|parsed| normalized(Some(parsed))).collect::<Vec<_>>()}),
            )
        }
        operation => panic!("unknown operation {operation}"),
    }
}

#[test]
fn valid_base64_embedding_matches_pinned_python_without_decoding() {
    let corpus: Corpus = serde_json::from_str(FIXTURE).unwrap();
    let case = corpus
        .cases
        .iter()
        .find(|case| case.name == "embeddings-base64-vector")
        .unwrap();
    let registry = EndpointRegistry::builtin().unwrap();
    let actual = run_case(&registry, case).expect("valid base64 embedding must parse");
    assert_eq!(actual, case.expect);
}

#[test]
fn numeric_embedding_serialization_is_byte_identical_to_the_contract_corpus() {
    let corpus: Corpus = serde_json::from_str(FIXTURE).unwrap();
    let registry = EndpointRegistry::builtin().unwrap();
    for name in [
        "embeddings-vectors",
        "embeddings-null-skipped",
        "embeddings-empty-vector",
    ] {
        let case = corpus.cases.iter().find(|case| case.name == name).unwrap();
        let expected = &case.expect["parsed"]["data"];
        let data: ResponseData = serde_json::from_value(expected.clone()).unwrap();
        let vectors: Vec<Vec<f64>> =
            serde_json::from_value(expected["embeddings"].clone()).unwrap();
        let wire = format!(
            "{{\"type\":\"embeddings\",\"embeddings\":{}}}",
            serde_json::to_string(&vectors).unwrap()
        );
        assert_eq!(
            serde_json::to_vec(&data).unwrap(),
            wire.as_bytes(),
            "{name}"
        );
        assert_eq!(
            serde_json::to_vec(&run_case(&registry, case).unwrap()).unwrap(),
            serde_json::to_vec(&case.expect).unwrap(),
            "{name}"
        );
    }
}

#[test]
fn openai_text_matches_pinned_python_wire_and_parse_vectors() {
    let corpus: Corpus = serde_json::from_str(FIXTURE).unwrap();
    assert_eq!(corpus.version, 1);
    assert_eq!(corpus.oracle.repo, "ai-dynamo/aiperf");
    assert_eq!(corpus.oracle.revision, PIN);
    assert_eq!(corpus.oracle.runner, "oracle-python-full");
    assert!(
        corpus
            .native_expectations_kind
            .contains("not oracle measurements")
    );
    assert!(corpus.oracle.runtime["python"].is_string());
    assert_eq!(
        corpus.oracle.runtime["packages"].as_object().unwrap().len(),
        6
    );
    assert_eq!(corpus.oracle.source_tree_sha256.len(), 64);
    assert!(!corpus.oracle.source_sha256.is_empty());
    assert!(!corpus.observables.is_empty());
    let registry = EndpointRegistry::builtin().unwrap();
    let mut seen_divergences = Vec::new();
    let mut failures = Vec::new();
    for case in &corpus.cases {
        let expected = if let Some(native) = &case.native {
            assert!(
                DIVERGENCES.contains(&case.name.as_str()),
                "{} unlisted divergence",
                case.name
            );
            assert!(
                native.reference.starts_with("declared divergence: "),
                "{} must state its declared divergence",
                case.name
            );
            seen_divergences.push(case.name.as_str());
            &native.expect
        } else {
            &case.expect
        };
        let actual = run_case(&registry, case).unwrap_or_else(|error| {
            eprintln!("{} native error: {error}", case.name);
            json!({"status": "error"})
        });
        let matches = if expected["status"] == "error" {
            actual["status"] == "error"
        } else {
            actual == *expected
        };
        if !matches {
            failures.push(format!(
                "{}\nexpected: {expected}\nactual: {actual}",
                case.name
            ));
        }
    }
    assert_eq!(seen_divergences, DIVERGENCES);
    assert!(
        failures.is_empty(),
        "{} mismatches:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// The two oracle expectations were checked by executing the pinned Python
/// replay path; native expectations remain declared dispositions.
#[test]
fn chat_tool_name_replay_matches_oracle_fixture_and_native_divergence() {
    let corpus: Corpus = serde_json::from_str(NAME_REPLAY_FIXTURE).unwrap();
    assert_eq!(corpus.version, 1);
    assert_eq!(corpus.oracle.repo, "ai-dynamo/aiperf");
    assert_eq!(corpus.oracle.revision, PIN);
    assert_eq!(corpus.oracle.runner, "oracle-python-full");
    assert_eq!(
        corpus.oracle.source_sha256["src/aiperf/endpoints/openai_chat.py"],
        json!("61b913f6c7836169816998b89eb758f72710048b30a8993b33528cf4b9d9e147")
    );
    assert_eq!(corpus.cases.len(), 2);
    let registry = EndpointRegistry::builtin().unwrap();
    for case in &corpus.cases {
        assert_eq!(case.operation, "replay");
        let native = case.native.as_ref().unwrap();
        assert_eq!(
            native.reference,
            "declared divergence: native concatenates streamed tool-call name fragments"
        );
        assert_ne!(
            native.expect, case.expect,
            "{} must distinguish native from the real oracle",
            case.name
        );
        let actual = run_case(&registry, case).unwrap();
        assert_eq!(actual, native.expect, "{}", case.name);
    }
}

/// Chat's list-shaped system merge prepends the shared prompt as its own text
/// part carrying the oracle's join separator (`_prepend_system_text` in
/// `aiperf/endpoints/base_endpoint.py` at the parity map's designated revision a4627193c2; the 62510dc2b reference has no separator and drops a dict part), so a server that
/// concatenates content parts reads the same text as the string branch.
#[test]
fn chat_list_shaped_system_merge_carries_the_join_separator() {
    let registry = EndpointRegistry::builtin().unwrap();
    let endpoint = registry
        .prepare(
            &EndpointId::new("chat").unwrap(),
            RawEndpointConfig {
                urls: vec!["http://localhost:8000".into()],
                ..Default::default()
            },
        )
        .unwrap();
    let turns = [Turn {
        raw_messages: Some(vec![json!({
            "role": "system",
            "content": [
                {"type": "text", "text": "authored"},
                {"type": "image_url", "image_url": {"url": "http://example/a.png"}},
            ],
        })]),
        ..Default::default()
    }];
    let request = PreparedRequest::new(
        "fixture-model",
        &turns,
        Some("prefix".into()),
        None,
        CreditPhase::Profiling,
        Some("fixture-request"),
        Some("fixture-session"),
        Some("fixture-conversation"),
    );
    let wire = endpoint
        .format_payload(&request)
        .unwrap()
        .materialize_standalone()
        .unwrap();
    let body: Value = serde_json::from_slice(&wire).unwrap();
    assert_eq!(
        body["messages"],
        json!([{
            "role": "system",
            "content": [
                {"type": "text", "text": "prefix\n\n"},
                {"type": "text", "text": "authored"},
                {"type": "image_url", "image_url": {"url": "http://example/a.png"}},
            ],
        }])
    );
}

/// The oracle gates the completions `max_tokens` field on truthiness
/// (`CompletionsEndpoint.format_payload` in its completions endpoint),
/// so a zero cap is omitted rather than sent as `max_tokens: 0`. Composition
/// clamps an authored non-positive cap to one before an endpoint sees the turn,
/// so the oracle corpus cannot carry this input; pin the endpoint boundary
/// directly instead.
#[test]
fn completions_endpoint_omits_a_zero_token_cap_like_the_oracle() {
    let registry = EndpointRegistry::builtin().unwrap();
    let endpoint = registry
        .prepare(
            &EndpointId::new("completions").unwrap(),
            RawEndpointConfig {
                urls: vec!["http://localhost:8000".into()],
                ..Default::default()
            },
        )
        .unwrap();
    for (max_tokens, expected) in [
        (
            Some(0),
            r#"{"prompt":"prompt","model":"fixture-model","stream":false}"#,
        ),
        (
            Some(1),
            r#"{"prompt":"prompt","model":"fixture-model","stream":false,"max_tokens":1}"#,
        ),
        (
            None,
            r#"{"prompt":"prompt","model":"fixture-model","stream":false}"#,
        ),
    ] {
        let turns = vec![Turn {
            texts: vec![Media::new(vec!["prompt".to_owned()])],
            max_tokens,
            ..Default::default()
        }];
        let request = PreparedRequest::new(
            "fixture-model",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            Some("fixture-request"),
            Some("fixture-session"),
            Some("fixture-conversation"),
        );
        let wire = endpoint
            .format_payload(&request)
            .unwrap()
            .materialize_standalone()
            .unwrap();
        assert_eq!(
            String::from_utf8(wire.to_vec()).unwrap(),
            expected,
            "max_tokens={max_tokens:?}"
        );
    }
}
