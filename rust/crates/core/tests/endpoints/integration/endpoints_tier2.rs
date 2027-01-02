// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use aiperf_core::endpoints::models::{EndpointError, Media, ModelEndpoint, RequestInfo, Turn};
use aiperf_core::endpoints::{
    AudioTranscriptionEndpoint, CohereRankingsEndpoint, EmbeddingsEndpoint, Endpoint,
    EndpointConfig, EndpointType, HfTeiRankingsEndpoint, HuggingFaceGenerateEndpoint,
    ImageEditEndpoint, ImageGenerationEndpoint, ImageRetrievalEndpoint, NimEmbeddingsEndpoint,
    NimRankingsEndpoint, PreparedEndpointBehavior, RawEndpoint, SolidoRagEndpoint,
    TemplateEndpoint, VideoGenerationEndpoint,
};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint_models::ResponseData;
use aiperf_core::model::exchange::endpoint_models::ServerResponse;
use serde_json::{Map, Value, json};
use std::sync::{Arc, Mutex};

fn plan_body(plan: aiperf_core::segment_store::BodyPlan) -> Value {
    serde_json::from_slice(&plan.materialize_standalone().unwrap()).unwrap()
}

fn config(endpoint_type: EndpointType) -> EndpointConfig {
    EndpointConfig {
        endpoint_type,
        urls: vec!["http://localhost:8000".into()],
        ..EndpointConfig::default()
    }
}

fn request(endpoint_type: EndpointType, turns: Vec<Turn>) -> RequestInfo {
    RequestInfo {
        model_endpoint: ModelEndpoint {
            primary_model_name: "default-model".into(),
            endpoint: config(endpoint_type),
        },
        turns,
        system_message: None,
        user_context_message: None,
        credit_phase: CreditPhase::Profiling,
        x_request_id: Some("req-1".into()),
        x_correlation_id: Some("corr-1".into()),
        conversation_id: Some("conv-1".into()),
    }
}

fn text(value: &str) -> Media {
    Media::new(vec![value.to_string()])
}

fn named(name: &str, values: &[&str]) -> Media {
    Media {
        name: name.into(),
        contents: values.iter().map(|value| (*value).to_string()).collect(),
        uuids: vec![],
    }
}

#[test]
fn audio_transcription_does_not_require_input_tokenization() {
    let descriptor = AudioTranscriptionEndpoint.descriptor();

    assert!(!descriptor.tokenizes_input);
    assert!(!descriptor.produces_tokens);
}

#[test]
fn audio_transcription_uses_raw_text_only_when_json_is_absent() {
    let endpoint = AudioTranscriptionEndpoint;
    let parsed = endpoint
        .parse_response(&ServerResponse {
            perf_ns: 1,
            json: None,
            raw: Some("plain transcript".into()),
        })
        .unwrap()
        .unwrap();
    assert_eq!(
        parsed.data,
        Some(ResponseData::Text {
            text: "plain transcript".into()
        })
    );

    // A JSON body is authoritative even when it carries no transcript: `{}`
    // yields no parsed response rather than falling back to the raw "{}" text
    // (oracle `is not None` branch).
    assert!(
        endpoint
            .parse_response(&ServerResponse {
                perf_ns: 2,
                json: Some(json!({})),
                raw: Some("{}".into()),
            })
            .unwrap()
            .is_none()
    );
}

#[test]
fn audio_transcription_model_follows_turn_then_extra_precedence() {
    let mut req = request(
        EndpointType::AudioTranscription,
        vec![Turn {
            model: Some("turn-model".into()),
            audios: vec![Media::new(vec!["wav,ZmFrZQ==".into()])],
            ..Turn::default()
        }],
    );
    let body = plan_body(AudioTranscriptionEndpoint.format_payload(&req).unwrap());
    assert_eq!(body["model"], "turn-model");

    req.model_endpoint.endpoint.extra = Some(Map::from_iter([
        ("model".into(), json!("endpoint-extra-model")),
        ("file".into(), json!("not-a-file")),
    ]));
    let body = plan_body(AudioTranscriptionEndpoint.format_payload(&req).unwrap());
    assert_eq!(body["model"], "endpoint-extra-model");
    assert_eq!(body["file"]["b64_data"], "ZmFrZQ==");

    req.turns[0].extra_body = Some(Map::from_iter([(
        "model".into(),
        json!("turn-extra-model"),
    )]));
    let body = plan_body(AudioTranscriptionEndpoint.format_payload(&req).unwrap());
    assert_eq!(body["model"], "turn-extra-model");
}

#[test]
fn audio_transcription_maps_supported_and_unknown_audio_formats() {
    for (format, content_type) in [
        ("wav", "audio/wav"),
        ("mp3", "audio/mpeg"),
        ("mpga", "audio/mpeg"),
        ("mpeg", "audio/mpeg"),
        ("flac", "audio/flac"),
        ("ogg", "audio/ogg"),
        ("m4a", "audio/mp4"),
        ("mp4", "audio/mp4"),
        ("webm", "audio/webm"),
        ("aiff", "audio/aiff"),
    ] {
        let body = plan_body(
            AudioTranscriptionEndpoint
                .format_payload(&request(
                    EndpointType::AudioTranscription,
                    vec![Turn {
                        audios: vec![Media::new(vec![format!("{format},ZmFrZQ==")])],
                        ..Turn::default()
                    }],
                ))
                .unwrap(),
        );
        assert_eq!(body["file"]["content_type"], content_type, "{format}");
        assert_eq!(
            body["file"]["filename"],
            format!("audio.{format}"),
            "{format}"
        );
        assert_eq!(body["file"]["b64_data"], "ZmFrZQ==", "{format}");
    }
}

#[test]
fn audio_transcription_rejects_missing_comma_or_empty_content() {
    // The oracle refuses only a missing comma (`_build_audio_field`) and an
    // entirely empty content (`format_payload`); an empty format or payload
    // half is accepted, see the test below.
    for (content, expected) in [
        ("missing-comma", "<fmt>,<b64>"),
        ("", "audio content is empty"),
    ] {
        let error = AudioTranscriptionEndpoint
            .format_payload(&request(
                EndpointType::AudioTranscription,
                vec![Turn {
                    audios: vec![Media::new(vec![content.into()])],
                    ..Turn::default()
                }],
            ))
            .unwrap_err();
        assert!(error.to_string().contains(expected), "{content:?}: {error}");
    }
}

#[test]
fn audio_transcription_accepts_empty_format_or_payload_like_the_oracle() {
    for (content, b64_data, filename, content_type) in [
        ("wav,", "", "audio.wav", "audio/wav"),
        (",ZmFrZQ==", "ZmFrZQ==", "audio.", "audio/"),
    ] {
        let body = plan_body(
            AudioTranscriptionEndpoint
                .format_payload(&request(
                    EndpointType::AudioTranscription,
                    vec![Turn {
                        audios: vec![Media::new(vec![content.into()])],
                        ..Turn::default()
                    }],
                ))
                .unwrap(),
        );
        assert_eq!(body["file"]["b64_data"], b64_data, "{content:?}");
        assert_eq!(body["file"]["filename"], filename, "{content:?}");
        assert_eq!(body["file"]["content_type"], content_type, "{content:?}");
    }
}

#[test]
fn ranking_dialects_format_parse_and_account_vendor_shapes() {
    let turn = Turn {
        model: Some("reranker".into()),
        texts: vec![
            named("queries", &["query", "ignored-query"]),
            named("passages", &["first", "second"]),
            named("ignored", &["not-on-wire"]),
        ],
        extra_body: Some(Map::from_iter([("top_n".into(), json!(2))])),
        ..Turn::default()
    };

    let nim = plan_body(
        NimRankingsEndpoint
            .format_payload(&request(EndpointType::NimRankings, vec![turn.clone()]))
            .unwrap(),
    );
    assert_eq!(nim["model"], "reranker");
    assert_eq!(nim["query"], json!({"text":"query"}));
    assert_eq!(nim["passages"][1], json!({"text":"second"}));
    assert_eq!(nim["top_n"], 2);
    assert_eq!(
        NimRankingsEndpoint.extract_payload_inputs(&nim).texts,
        vec!["query", "first", "second"]
    );

    let cohere = plan_body(
        CohereRankingsEndpoint
            .format_payload(&request(EndpointType::CohereRankings, vec![turn.clone()]))
            .unwrap(),
    );
    assert_eq!(cohere["query"], "query");
    assert_eq!(cohere["documents"], json!(["first", "second"]));
    let parsed = CohereRankingsEndpoint
        .parse_response(&ServerResponse::from_json(
            7,
            json!({"results":[{"index":1,"relevance_score":0.75,"document":"ignored"}]}),
        ))
        .unwrap()
        .unwrap();
    assert_eq!(
        parsed.data,
        Some(ResponseData::Rankings {
            rankings: vec![json!({"index":1,"score":0.75})]
        })
    );

    let hf = plan_body(
        HfTeiRankingsEndpoint
            .format_payload(&request(EndpointType::HfTeiRankings, vec![turn]))
            .unwrap(),
    );
    assert_eq!(hf["texts"], json!(["first", "second"]));
    let parsed = HfTeiRankingsEndpoint
        .parse_response(&ServerResponse::from_json(
            8,
            json!([{"index":0,"score":0.9}]),
        ))
        .unwrap()
        .unwrap();
    assert!(matches!(parsed.data, Some(ResponseData::Rankings { .. })));

    let authored_empty = plan_body(
        NimRankingsEndpoint
            .format_payload(&request(
                EndpointType::NimRankings,
                vec![Turn {
                    texts: vec![named("query", &[""]), named("passages", &["", "kept"])],
                    ..Turn::default()
                }],
            ))
            .unwrap(),
    );
    assert_eq!(authored_empty["query"]["text"], "");
    assert_eq!(
        authored_empty["passages"],
        json!([{"text":""},{"text":"kept"}])
    );
}

#[test]
fn cohere_rankings_accepts_top_level_lists() {
    let parsed = CohereRankingsEndpoint
        .parse_response(&ServerResponse::from_json(
            7,
            json!([
                {"index":1,"score":0.87,"document":"b"},
                {"index":0,"score":0.02,"document":"a"},
            ]),
        ))
        .unwrap()
        .unwrap();
    assert_eq!(
        parsed.data,
        Some(ResponseData::Rankings {
            rankings: vec![
                json!({"index":1,"score":0.87}),
                json!({"index":0,"score":0.02}),
            ]
        })
    );
}

#[test]
fn cohere_rankings_top_level_list_skips_only_missing_and_null_scores() {
    let parsed = CohereRankingsEndpoint
        .parse_response(&ServerResponse::from_json(
            7,
            json!([
                {"index":0},
                {"index":1,"score":null},
                {"score":0},
                {"index":3,"score":false},
                {"index":4,"score":"high"},
            ]),
        ))
        .unwrap()
        .unwrap();
    assert_eq!(
        parsed.data,
        Some(ResponseData::Rankings {
            rankings: vec![
                json!({"index":null,"score":0}),
                json!({"index":3,"score":false}),
                json!({"index":4,"score":"high"}),
            ]
        })
    );

    for body in [json!([]), json!([{"index":0}, {"index":1,"score":null}])] {
        assert!(
            CohereRankingsEndpoint
                .parse_response(&ServerResponse::from_json(7, body.clone()))
                .unwrap()
                .is_none(),
            "{body}"
        );
    }
}

#[test]
fn cohere_rankings_rejects_a_top_level_list_with_a_non_object_entry() {
    let error = CohereRankingsEndpoint
        .parse_response(&ServerResponse::from_json(
            7,
            json!([{"index":0,"score":0.9}, "malformed"]),
        ))
        .expect_err("a non-object top-level entry must fail the whole extraction");
    assert!(matches!(error, EndpointError::InvalidResponse(_)));
}

/// A rankings request accepts four inputs it cannot put on the wire: an
/// authored `max_tokens`, a text with an unknown name, every query after the
/// first, and an empty passage list. The Python oracle
/// (`BaseRankingsEndpoint.format_payload`) keeps the same payload and warns
/// once per dropped input; the native formatter must disclose them too
/// instead of dropping them silently, in the oracle's order.
#[test]
fn ranking_formatter_discloses_each_dropped_input() {
    const MAX_TOKENS: &str = "max_tokens=16";
    const UNKNOWN_NAME: &str = "text_name=prompt";
    const MULTIPLE_QUERIES: &str = "query_count=2";
    const NO_PASSAGES: &str = "no passages to rank";

    let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        NimRankingsEndpoint.format_payload(&request(
            EndpointType::NimRankings,
            vec![Turn {
                max_tokens: Some(16),
                texts: vec![
                    named("queries", &["first", "second"]),
                    named("prompt", &["not-on-wire"]),
                ],
                ..Turn::default()
            }],
        ))
    });
    let payload = plan_body(result.unwrap());
    assert_eq!(payload["query"], json!({"text": "first"}));
    assert_eq!(payload["passages"], json!([]));
    let positions = [MAX_TOKENS, UNKNOWN_NAME, MULTIPLE_QUERIES, NO_PASSAGES].map(|marker| {
        logs.find(marker)
            .unwrap_or_else(|| panic!("{marker:?} missing from: {logs}"))
    });
    assert!(
        positions.windows(2).all(|pair| pair[0] < pair[1]),
        "the warnings must keep the oracle's order {positions:?}: {logs}"
    );
}

/// The prepared dispatch path shares `format_rankings` with the direct path,
/// so it must disclose the same dropped input.
#[test]
fn prepared_ranking_formatter_discloses_a_dropped_input() {
    let info = request(
        EndpointType::NimRankings,
        vec![Turn {
            texts: vec![named("query", &["only"]), named("prompt", &["not-on-wire"])],
            ..Turn::default()
        }],
    );
    let prepared = aiperf_core::endpoints::PreparedRequest::from(&info);
    let config = aiperf_core::endpoints::RawEndpointConfig::from(&info.model_endpoint.endpoint);
    let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        NimRankingsEndpoint.format_prepared_payload(&prepared, &config)
    });
    let payload = plan_body(result.unwrap());
    assert_eq!(payload["query"], json!({"text": "only"}));
    assert!(
        logs.contains("text_name=prompt"),
        "the prepared path must disclose the dropped text name: {logs}"
    );
}

/// The same four conditions stay silent when they do not hold. `max_tokens`
/// of zero is falsy in the oracle, so it must not warn either.
#[test]
fn ranking_formatter_stays_quiet_for_a_well_formed_request() {
    let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        CohereRankingsEndpoint.format_payload(&request(
            EndpointType::CohereRankings,
            vec![Turn {
                max_tokens: Some(0),
                texts: vec![
                    named("query", &["only"]),
                    named("passages", &["first", "second"]),
                ],
                ..Turn::default()
            }],
        ))
    });
    let payload = plan_body(result.unwrap());
    assert_eq!(payload["query"], "only");
    for unexpected in [
        "max_tokens",
        "text_name=",
        "query_count=",
        "no passages to rank",
    ] {
        assert!(
            !logs.contains(unexpected),
            "a well-formed rankings request must not disclose {unexpected:?}: {logs}"
        );
    }
}

#[test]
fn cohere_rankings_rejects_a_results_list_with_a_non_object_entry() {
    // The oracle's `extract_rankings` builds the whole list in one
    // comprehension over `r.get(...)`, so a single non-dict entry fails the
    // entire extraction (cohere_rankings.py at the pin). Dropping the entry
    // and keeping the rest would record a success the oracle never records.
    for body in [
        json!({"results":[{"index":0,"relevance_score":0.9},"a"]}),
        json!({"results":["a",{"index":0,"relevance_score":0.9}]}),
        json!({"results":[{"index":0,"relevance_score":0.9},["nested"]]}),
        json!({"results":[{"index":0,"relevance_score":0.9},null]}),
    ] {
        let error = CohereRankingsEndpoint
            .parse_response(&ServerResponse::from_json(9, body.clone()))
            .expect_err(&format!("{body}: mixed malformed results must fail"));
        assert!(
            error.to_string().contains("must be JSON objects"),
            "{body}: {error}"
        );
    }

    // Every-object lists (including an empty one) keep the tolerant parse.
    let parsed = CohereRankingsEndpoint
        .parse_response(&ServerResponse::from_json(
            9,
            json!({"results":[{"index":0,"relevance_score":0.9},{"index":1}]}),
        ))
        .unwrap()
        .unwrap();
    assert_eq!(
        parsed.data,
        Some(ResponseData::Rankings {
            rankings: vec![
                json!({"index":0,"score":0.9}),
                json!({"index":1,"score":null}),
            ]
        })
    );
    assert!(
        CohereRankingsEndpoint
            .parse_response(&ServerResponse::from_json(9, json!({"results":[]})))
            .unwrap()
            .is_none()
    );
}

#[test]
fn nim_embeddings_pairs_multimodal_inputs_and_preserves_strict_parser() {
    let mut req = request(
        EndpointType::NimEmbeddings,
        vec![Turn {
            texts: vec![Media::new(vec![
                "describe one".into(),
                "describe two".into(),
            ])],
            images: vec![Media::new(vec![
                "data:image/png;base64,one".into(),
                "data:image/png;base64,two".into(),
            ])],
            ..Turn::default()
        }],
    );
    let body = plan_body(NimEmbeddingsEndpoint.format_payload(&req).unwrap());
    assert_eq!(
        body["input"],
        json!([
            "describe one data:image/png;base64,one",
            "describe two data:image/png;base64,two"
        ])
    );
    req.turns[0].images[0].contents.pop();
    assert!(
        NimEmbeddingsEndpoint
            .format_payload(&req)
            .unwrap_err()
            .to_string()
            .contains("same length")
    );
    assert!(
        NimEmbeddingsEndpoint
            .parse_response(&ServerResponse::from_json(
                9,
                json!({"data":[{"object":"wrong","embedding":[1.0]}]})
            ))
            .is_err()
    );
    for empty_data in [Value::Null, json!([]), json!({})] {
        assert!(
            NimEmbeddingsEndpoint
                .parse_response(&ServerResponse::from_json(9, json!({"data":empty_data})))
                .unwrap()
                .is_none()
        );
    }
}

/// Records the message of every `ERROR` event emitted on the calling thread.
///
/// `enabled` admits only `ERROR`, so a recorded message is itself the proof
/// that the diagnostic carries the oracle's level.
#[derive(Default)]
struct ErrorMessages(Arc<Mutex<Vec<String>>>);

impl tracing::Subscriber for ErrorMessages {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        *metadata.level() == tracing::Level::ERROR
    }

    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        struct Message(String);

        impl tracing::field::Visit for Message {
            fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                if field.name() == "message" {
                    self.0 = value.to_string();
                }
            }

            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                if field.name() == "message" {
                    self.0 = format!("{value:?}");
                }
            }
        }

        let mut message = Message(String::new());
        event.record(&mut message);
        self.0.lock().unwrap().push(message.0);
    }

    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

/// Run `f` with a thread-local subscriber and return the `ERROR` messages it saw.
fn capture_errors<T>(f: impl FnOnce() -> T) -> (T, Vec<String>) {
    let messages = Arc::new(Mutex::new(Vec::new()));
    let value = tracing::subscriber::with_default(ErrorMessages(Arc::clone(&messages)), f);
    let messages = messages.lock().unwrap().clone();
    (value, messages)
}

#[test]
fn embeddings_report_unsupported_max_tokens_as_a_log_only_diagnostic() {
    const DIAGNOSTIC: &str = "Max_tokens is provided but is not supported for embeddings.";

    // The pinned oracle's `EmbeddingsEndpoint._validate_and_get_turn`
    // (the oracle's embeddings endpoint validation) logs this at ERROR level
    // and carries on; `NIMEmbeddingsEndpoint` inherits the same check. Neither
    // embeddings wire format carries the field, so the payload is unchanged.
    let openai = request(
        EndpointType::Embeddings,
        vec![Turn {
            texts: vec![text("embed me")],
            max_tokens: Some(7),
            ..Turn::default()
        }],
    );
    let (body, messages) =
        capture_errors(|| plan_body(EmbeddingsEndpoint.format_payload(&openai).unwrap()));
    assert_eq!(
        body,
        json!({"model": "default-model", "input": ["embed me"]})
    );
    assert_eq!(messages.len(), 1, "{messages:?}");
    // `record_debug` renders the message as a quoted debug string.
    assert_eq!(messages[0].trim_matches('"'), DIAGNOSTIC, "{messages:?}");

    let nim = request(
        EndpointType::NimEmbeddings,
        vec![Turn {
            texts: vec![text("embed me")],
            max_tokens: Some(7),
            ..Turn::default()
        }],
    );
    let (body, messages) =
        capture_errors(|| plan_body(NimEmbeddingsEndpoint.format_payload(&nim).unwrap()));
    assert_eq!(
        body,
        json!({"model": "default-model", "input": ["embed me"]})
    );
    assert_eq!(messages.len(), 1, "{messages:?}");
    // `record_debug` renders the message as a quoted debug string.
    assert_eq!(messages[0].trim_matches('"'), DIAGNOSTIC, "{messages:?}");

    // The oracle's `if turn.max_tokens:` is Python truthiness over `int | None`,
    // so an absent or zero value stays silent on both dialects.
    for max_tokens in [None, Some(0)] {
        let openai = request(
            EndpointType::Embeddings,
            vec![Turn {
                texts: vec![text("embed me")],
                max_tokens,
                ..Turn::default()
            }],
        );
        let (_, messages) =
            capture_errors(|| plan_body(EmbeddingsEndpoint.format_payload(&openai).unwrap()));
        assert!(messages.is_empty(), "{messages:?}");

        let nim = request(
            EndpointType::NimEmbeddings,
            vec![Turn {
                texts: vec![text("embed me")],
                max_tokens,
                ..Turn::default()
            }],
        );
        let (_, messages) =
            capture_errors(|| plan_body(NimEmbeddingsEndpoint.format_payload(&nim).unwrap()));
        assert!(messages.is_empty(), "{messages:?}");
    }
}

#[test]
fn huggingface_generate_uses_streaming_path_and_incremental_token_text() {
    let mut req = request(
        EndpointType::HuggingfaceGenerate,
        vec![Turn {
            texts: vec![Media::new(vec!["hello".into(), "world".into()])],
            max_tokens: Some(17),
            extra_body: Some(Map::from_iter([("details".into(), Value::Bool(true))])),
            ..Turn::default()
        }],
    );
    req.model_endpoint.endpoint.extra = Some(Map::from_iter([("temperature".into(), json!(0.2))]));
    let body = plan_body(HuggingFaceGenerateEndpoint.format_payload(&req).unwrap());
    assert_eq!(body["inputs"], "hello world");
    assert_eq!(body["parameters"]["max_new_tokens"], 17);
    assert_eq!(body["parameters"]["temperature"], 0.2);
    assert_eq!(body["details"], true);
    assert_eq!(
        HuggingFaceGenerateEndpoint.descriptor().streaming_path,
        Some("/generate_stream")
    );

    req.model_endpoint.endpoint.streaming = true;
    let parsed = HuggingFaceGenerateEndpoint
        .parse_response_with_config(
            &ServerResponse::from_json(
                10,
                json!({"token":{"text":"!"},"generated_text":"hello world!"}),
            ),
            &req.model_endpoint.endpoint,
        )
        .unwrap()
        .unwrap();
    assert_eq!(parsed.data, Some(ResponseData::Text { text: "!".into() }));

    req.model_endpoint.endpoint.streaming = false;
    let parsed = HuggingFaceGenerateEndpoint
        .parse_response_with_config(
            &ServerResponse::from_json(11, json!([{"generated_text":"complete"}])),
            &req.model_endpoint.endpoint,
        )
        .unwrap()
        .unwrap();
    assert_eq!(parsed.data.unwrap().get_text(), "complete");
}

#[test]
fn image_generation_and_edit_cover_streaming_full_and_multipart_descriptor_shapes() {
    let mut generation = request(
        EndpointType::ImageGeneration,
        vec![Turn {
            model: Some("flux".into()),
            texts: vec![text("draw a fox")],
            ..Turn::default()
        }],
    );
    generation.model_endpoint.endpoint.streaming = true;
    let body = plan_body(ImageGenerationEndpoint.format_payload(&generation).unwrap());
    assert_eq!(
        body,
        json!({"prompt":"draw a fox","model":"flux","response_format":"b64_json","n":1,"stream":true})
    );
    let partial = ImageGenerationEndpoint
        .parse_response(&ServerResponse::from_json(
            12,
            json!({"b64_json":"partial","partial_image_index":2}),
        ))
        .unwrap()
        .unwrap();
    let Some(ResponseData::Images(partial)) = partial.data else {
        panic!("expected images")
    };
    assert_eq!(partial.images[0].partial_image_index, Some(2));

    let mut edit = request(
        EndpointType::ImageEdit,
        vec![Turn {
            texts: vec![text("make it blue")],
            images: vec![Media::new(vec!["iVBORw0KGgoAAAA".into()])],
            extra_body: Some(Map::from_iter([
                ("prompt".into(), json!("hijack")),
                ("seed".into(), json!(5)),
            ])),
            ..Turn::default()
        }],
    );
    edit.model_endpoint.endpoint.extra = Some(Map::from_iter([("size".into(), json!("512x512"))]));
    let body = plan_body(ImageEditEndpoint.format_payload(&edit).unwrap());
    assert_eq!(body["prompt"], "make it blue");
    assert_eq!(body["image"]["content_type"], "image/png");
    assert_eq!(body["image"]["filename"], "image.png");
    assert_eq!(body["seed"], 5);
    assert!(ImageEditEndpoint.descriptor().requires_form_data);

    let full = ImageEditEndpoint
        .parse_response(&ServerResponse::from_json(
            13,
            json!({"data":[{"url":"https://cdn/result.png","revised_prompt":"blue"}],"usage":{"prompt_tokens":4}}),
        ))
        .unwrap()
        .unwrap();
    let Some(ResponseData::Images(full)) = full.data else {
        panic!("expected images")
    };
    assert_eq!(full.images[0].revised_prompt.as_deref(), Some("blue"));
}

#[test]
fn video_image_retrieval_and_solido_preserve_non_text_response_data() {
    let video = plan_body(
        VideoGenerationEndpoint
            .format_payload(&request(
                EndpointType::VideoGeneration,
                vec![Turn {
                    texts: vec![text("animate")],
                    extra_body: Some(Map::from_iter([("seconds".into(), json!(8))])),
                    ..Turn::default()
                }],
            ))
            .unwrap(),
    );
    assert_eq!(video["seconds"], 8);
    assert!(VideoGenerationEndpoint.descriptor().requires_polling);
    let parsed = VideoGenerationEndpoint
        .parse_response(&ServerResponse::from_json(
            14,
            json!({"id":"video-1","status":"completed","progress":100,"url":"/content","inference_time_s":1.5}),
        ))
        .unwrap()
        .unwrap();
    let Some(ResponseData::Video(video)) = parsed.data else {
        panic!("expected video")
    };
    assert_eq!(video.video_id.as_deref(), Some("video-1"));
    assert_eq!(video.status.as_deref(), Some("completed"));

    let retrieval_body = plan_body(
        ImageRetrievalEndpoint
            .format_payload(&request(
                EndpointType::ImageRetrieval,
                vec![Turn {
                    images: vec![Media::new(vec![
                        "data:image/png;base64,a".into(),
                        "data:image/png;base64,b".into(),
                    ])],
                    ..Turn::default()
                }],
            ))
            .unwrap(),
    );
    assert_eq!(
        ImageRetrievalEndpoint
            .extract_payload_inputs(&retrieval_body)
            .image_count,
        2
    );
    assert!(ImageRetrievalEndpoint.descriptor().requires_inline_media);
    let parsed = ImageRetrievalEndpoint
        .parse_response(&ServerResponse::from_json(
            15,
            json!({"data":[{"index":0,"bounding_boxes":{}}]}),
        ))
        .unwrap()
        .unwrap();
    assert!(matches!(
        parsed.data,
        Some(ResponseData::ImageRetrieval { .. })
    ));

    let solido = plan_body(
        SolidoRagEndpoint
            .format_payload(&request(
                EndpointType::SolidoRag,
                vec![Turn {
                    texts: vec![Media::new(vec!["one".into(), "two".into()])],
                    ..Turn::default()
                }],
            ))
            .unwrap(),
    );
    assert_eq!(solido["query"], json!(["one", "two"]));
    let parsed = SolidoRagEndpoint
        .parse_response(&ServerResponse::from_json(
            16,
            json!({"content":"answer","sources":[{"id":"doc"}]}),
        ))
        .unwrap()
        .unwrap();
    assert_eq!(parsed.data.unwrap().get_text(), "answer");
    assert_eq!(parsed.sources, Some(json!([{"id":"doc"}])));
}

#[test]
fn raw_and_template_support_jmespath_autodetect_and_full_jinja_context() {
    let raw_body = json!({"custom":true});
    let raw_req = request(
        EndpointType::Raw,
        vec![Turn {
            raw_payload: Some(raw_body.clone()),
            ..Turn::default()
        }],
    );
    assert_eq!(
        plan_body(RawEndpoint.format_payload(&raw_req).unwrap()),
        raw_body
    );

    let mut raw_config = config(EndpointType::Raw);
    raw_config.response_field = Some("result.items".into());
    let parsed = RawEndpoint
        .parse_response_with_config(
            &ServerResponse::from_json(17, json!({"result":{"items":[{"index":0,"score":1.0}]}})),
            &raw_config,
        )
        .unwrap()
        .unwrap();
    assert!(matches!(parsed.data, Some(ResponseData::Rankings { .. })));

    raw_config.response_field = Some("!!! invalid !!!".into());
    let parsed = RawEndpoint
        .parse_response_with_config(
            &ServerResponse::from_json(18, json!({"content":"fallback"})),
            &raw_config,
        )
        .unwrap()
        .unwrap();
    assert_eq!(parsed.data.unwrap().get_text(), "fallback");

    let mut template_req = request(
        EndpointType::Template,
        vec![Turn {
            model: Some("templated-model".into()),
            max_tokens: Some(12),
            texts: vec![named("query", &["what?"]), named("passages", &["a", "b"])],
            images: vec![named("main", &["data:image/png;base64,x"])],
            extra_body: Some(Map::from_iter([("seed".into(), json!(3))])),
            ..Turn::default()
        }],
    );
    template_req.model_endpoint.endpoint.template = Some(
        r#"{"query":{{ query|tojson }},"passages":{{ passages|tojson }},"model":{{ model|tojson }},"max_tokens":{{ max_tokens }},"correlation":{{ request_info.x_correlation_id|tojson }}}"#.into(),
    );
    template_req.model_endpoint.endpoint.extra =
        Some(Map::from_iter([("temperature".into(), json!(0.4))]));
    let rendered = plan_body(TemplateEndpoint.format_payload(&template_req).unwrap());
    assert_eq!(rendered["query"], "what?");
    assert_eq!(rendered["passages"], json!(["a", "b"]));
    assert_eq!(rendered["model"], "templated-model");
    assert_eq!(rendered["correlation"], "corr-1");
    assert_eq!(rendered["temperature"], 0.4);
    assert_eq!(rendered["seed"], 3);

    template_req.model_endpoint.endpoint.response_field = Some("result.text".into());
    let parsed = TemplateEndpoint
        .parse_response_with_config(
            &ServerResponse::from_json(19, json!({"result":{"text":"selected"}})),
            &template_req.model_endpoint.endpoint,
        )
        .unwrap()
        .unwrap();
    assert_eq!(parsed.data.unwrap().get_text(), "selected");
    assert!(
        TemplateEndpoint
            .parse_response_with_config(
                &ServerResponse::from_json(20, json!({"content":"must-not-fallback"})),
                &template_req.model_endpoint.endpoint,
            )
            .unwrap()
            .is_none()
    );
}
