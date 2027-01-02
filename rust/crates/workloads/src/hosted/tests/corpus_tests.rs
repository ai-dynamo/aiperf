// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Config-v2 preparation to raw engine-visible prompt evidence.

use super::scripted_engine::zero_delay_host;
use crate::hosted::*;
use aiperf_core::model::exchange::TextTokenizer;
use serde_json::json;

fn config(dataset: serde_json::Value) -> String {
    json!({"schemaVersion":"2.0", "benchmark": {
        "model":"mock-model",
        "endpoint":{"type":"chat", "url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"cl100k_base"}, "dataset":dataset,
        "phases":{"type":"concurrency", "concurrency":1, "requests":1}
    }})
    .to_string()
}

fn prepared(text: &str) -> Result<PreparedWorkload, EmbedError> {
    prepare(
        AuthoredRun {
            config: ConfigSource::Text(text),
            overrides: RunOverrides::default(),
        },
        &HostEnvironment::default(),
    )
}

fn first(prepared: PreparedWorkload) -> SubmitRequest {
    let mut host = prepared
        .participant(HostDisclosure {
            label: "scripted engine".into(),
            facts: Default::default(),
        })
        .unwrap();
    let output = host
        .start(
            SimInstant::from_nanos(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let output = zero_delay_host(output, &mut host);
    output
        .submits
        .into_iter()
        .next()
        .expect("one token-only submission")
}

#[test]
fn text_is_tokenized_during_prepare_with_the_resolved_tokenizer() {
    let text = "hello 🍎 world";
    let doc = config(
        json!({"type":"file", "format":"single_turn", "sampling":"sequential", "records":[{"text":text, "output_length":1}]}),
    );
    let workload = prepared(&doc).unwrap();
    let expected = aiperf_core::tokenizers::TiktokenTokenizer::new(
        aiperf_core::tokenizers::TiktokenEncoding::Cl100kBase,
    )
    .encode(text)
    .unwrap();
    assert_eq!(workload.summary().prompt_tokens, expected.len() as u64);
    let request = first(workload);
    assert_eq!(&*request.prompt.ids, expected);
    assert!(
        matches!(request.prompt.provenance.source, PromptSource::Tokenizer { name, .. } if name == "cl100k_base")
    );
}

#[test]
fn scheduled_emission_uses_materialized_phase_and_conversation_identity() {
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::new(
        aiperf_core::tokenizers::TiktokenEncoding::Cl100kBase,
    );
    for (phase, expected) in [
        ("warmup", "authored-conversation:warmup"),
        ("profiling", "authored-conversation:profiling"),
    ] {
        let mut doc: serde_json::Value = serde_json::from_str(&config(json!({
            "type":"file", "format":"single_turn", "sampling":"sequential",
            "records":[{
                "session_id":"authored-conversation",
                "text":"hello",
                "output_length":1
            }]
        })))
        .unwrap();
        doc["benchmark"]["endpoint"] = json!({
            "type":"template",
            "url":"http://127.0.0.1:9",
            "template":{
                "body":"{\"prompt\":\"{{ request_info.conversation_id }}:{{ request_info.credit_phase }}\"}"
            }
        });
        doc["benchmark"]["phases"]["kind"] = json!(phase);
        doc["benchmark"]["phases"]["name"] = json!(phase);
        if phase == "warmup" {
            let warmup = doc["benchmark"]["phases"].clone();
            doc["benchmark"]["phases"] = json!([
                warmup,
                {
                    "type":"concurrency",
                    "name":"profiling",
                    "kind":"profiling",
                    "concurrency":1,
                    "requests":1
                }
            ]);
        }
        let request = first(prepared(&doc.to_string()).unwrap());
        let rendered = tokenizer.decode(&request.prompt.ids).unwrap();
        assert_eq!(rendered, expected, "unexpected rendering for phase {phase}");
        assert_eq!(request.prompt.provenance.identity, PromptIdentity::Authored);
    }
}

#[test]
fn authored_token_ids_bypass_materialized_body_rendering() {
    let authored = [11, 22, 33, 55];
    let doc = config(json!({
        "type":"file", "format":"single_turn", "sampling":"sequential",
        "records":[{
            "session_id":"token-native",
            "raw_token_ids":authored,
            "output_length":1
        }]
    }));
    let request = first(prepared(&doc).unwrap());
    assert_eq!(&*request.prompt.ids, authored);
    assert_eq!(request.prompt.provenance.identity, PromptIdentity::Authored);
}

#[test]
fn image_format_without_processor_geometry_is_refused_at_prepare() {
    let doc = config(
        json!({"type":"synthetic", "entries":1, "prompts":{"isl":8,"osl":1}, "images":{"batch_size":1,"format":"png","height":{"value":8},"width":{"value":8},"source":"noise","source_sampling":"sequential"}}),
    );
    assert!(
        matches!(prepared(&doc), Err(EmbedError::Unsupported { what, .. }) if what.contains("geometry"))
    );
}

#[test]
fn recorded_lengths_without_content_are_length_only_in_submission_and_stamp() {
    let doc = config(json!({
        "type":"file", "format":"mooncake_trace", "sampling":"sequential",
        "records":[{"timestamp":0,"input_length":6,"output_length":1}]
    }));
    let workload = prepared(&doc).unwrap();
    let mix = workload.summary().prompt_identity;
    let mut host = workload
        .participant(HostDisclosure {
            label: "length-only proof".into(),
            facts: Default::default(),
        })
        .unwrap();
    let output = host
        .start(
            SimInstant::from_nanos(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let output = zero_delay_host(output, &mut host);
    let request = output.submits.first().expect("one recorded request");
    let failed = host.abort(AbortCause::Host("stamp proof".into()), None);
    let report = failed.report.to_json();
    println!(
        "length_only_tokens={} prompt_provenance={:?} stamp={}",
        mix.length_only_tokens, request.prompt.provenance, report["stamp"]
    );
    assert_eq!(request.prompt.ids.len(), 6);
    assert_eq!(
        request.prompt.provenance.identity,
        PromptIdentity::LengthOnly
    );
    assert!(
        matches!(&request.prompt.provenance.source, PromptSource::Synthesized { scheme } if scheme == "embed-recorded-length-only")
    );
    assert_eq!(mix.length_only_tokens, 6);
    assert_eq!(mix.authored_tokens, 0);
    assert_eq!(report["stamp"]["prompt_identity"]["length_only_tokens"], 6);
    assert!(report["stamp"]["weakened_conditions"]
        .as_array()
        .unwrap()
        .contains(&json!("LengthOnly prompt identity preserves geometry, not authored cross-request prefix identity")));
}

#[test]
fn file_image_part_without_encoder_geometry_is_refused_at_prepare() {
    let doc = config(json!({
        "type":"file", "format":"single_turn", "sampling":"sequential",
        "records":[{"text":"hello", "image":"data:image/png;base64,aW1hZ2U=", "output_length":1}]
    }));
    let error = prepared(&doc).err().expect("file media must not disappear");
    assert!(
        matches!(error, EmbedError::Unsupported { ref what, .. } if what == "image encoder geometry"),
        "{error}"
    );
}

/// The registry selects a loader by the normalized format name, so
/// `H_CUA_PERF` and `h-cua-perf` reach the same image-bearing loader as
/// `h_cua_perf`. Preparation must inventory that media kind for every
/// spelling: otherwise the alias slips past the geometry gate and the run
/// proceeds to read the corpus (and fetch a remote path) instead of being
/// refused.
#[test]
fn h_cua_perf_format_aliases_are_refused_at_prepare_like_the_canonical_name() {
    let refusal = |format: &str| {
        let doc = config(json!({
            "type":"file", "format":format, "sampling":"sequential",
            "records":[{"text":"hello", "output_length":1}]
        }));
        let Err(error) = prepared(&doc) else {
            panic!("format {format:?} must be refused at prepare");
        };
        error
    };
    let canonical = refusal("h_cua_perf");
    assert!(
        matches!(canonical, EmbedError::Unsupported { ref what, .. } if what == "image encoder geometry"),
        "{canonical}"
    );
    let canonical_debug = format!("{canonical:?}");
    for alias in ["H_CUA_PERF", "h-cua-perf"] {
        let error = refusal(alias);
        assert!(
            matches!(error, EmbedError::Unsupported { ref what, .. } if what == "image encoder geometry"),
            "{alias:?}: {error}"
        );
        assert_eq!(
            format!("{error:?}"),
            canonical_debug,
            "{alias:?} must be refused exactly as the canonical spelling"
        );
    }
}

fn encode_base64(bytes: &[u8]) -> String {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// The hosted resolver refuses a local media path before any read, so the
/// geometry gate is reached only by an already-encoded value.
fn assert_local_media_refused_by_resolver(result: Result<PreparedWorkload, EmbedError>) {
    let error = result.err().expect("a local media path must be refused");
    let chain = format!("{error:?}");
    assert!(
        chain.contains("requires file or network I/O")
            && !chain.contains("failed to read media file"),
        "{chain}"
    );
}

#[test]
fn file_video_only_part_without_geometry_is_refused_at_prepare() {
    let dir = tempfile::tempdir().unwrap();
    let video = dir.path().join("sample.mp4");
    // Generated offline with ffmpeg: one black 2x2 MPEG-4 frame; ffprobe
    // confirms codec, dimensions and one frame. No runtime subprocess needed.
    let bytes = include_bytes!("fixtures/black-frame.mp4");
    std::fs::write(&video, bytes).unwrap();
    let doc = |video: serde_json::Value| {
        config(
            json!({"type":"file","format":"single_turn","sampling":"sequential",
            "records":[{"video":video,"output_length":1}]}),
        )
    };
    assert_local_media_refused_by_resolver(prepared(&doc(json!(video))));
    let encoded = format!("data:video/mp4;base64,{}", encode_base64(bytes));
    let error = prepared(&doc(json!(encoded)))
        .err()
        .expect("video must reach the per-turn guard");
    assert!(matches!(error, EmbedError::Unsupported { what, why }
        if what == "media geometry" && why.contains("audio/video")));
}

#[test]
fn file_audio_part_without_geometry_is_refused_at_prepare() {
    let dir = tempfile::tempdir().unwrap();
    let audio = dir.path().join("sample.wav");
    // One PCM16 mono sample: valid local media, not a missing-file refusal.
    let bytes = b"RIFF\x26\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\x3e\x00\x00\x00\x7d\x00\x00\x02\x00\x10\x00data\x02\x00\x00\x00\x00\x00";
    std::fs::write(&audio, bytes).unwrap();
    let doc = |audio: serde_json::Value| {
        let mut doc: serde_json::Value = serde_json::from_str(&config(json!({
            "type":"file", "format":"single_turn", "sampling":"sequential",
            "records":[{"audio":audio, "output_length":1}]
        })))
        .unwrap();
        doc["benchmark"]["endpoint"]["type"] = json!("audio_transcription");
        doc["benchmark"]["endpoint"]["streaming"] = json!(false);
        doc["benchmark"]
            .as_object_mut()
            .unwrap()
            .remove("tokenizer");
        doc.to_string()
    };
    assert_local_media_refused_by_resolver(prepared(&doc(json!(audio))));
    // `format,base64` is the already-encoded audio form the resolver passes.
    let encoded = format!("wav,{}", encode_base64(bytes));
    let error = prepared(&doc(json!(encoded)))
        .err()
        .expect("file media must not disappear");
    assert!(
        matches!(error, EmbedError::Unsupported { ref what, .. } if what == "media geometry"),
        "{error:?}"
    );
}

#[test]
fn other_recorded_length_only_formats_preserve_geometry_not_authored_identity() {
    let dir = tempfile::tempdir().unwrap();
    let csv = dir.path().join("burst.csv");
    std::fs::write(&csv, "Timestamp,Request tokens,Response tokens\n0,6,1\n").unwrap();
    for dataset in [
        json!({"type":"file","format":"burst_gpt_trace","sampling":"sequential","path":csv}),
        json!({"type":"file","format":"bailian_trace","sampling":"sequential","records":[
            {"chat_id":101,"parent_chat_id":-1,"timestamp":0,"input_length":6,"output_length":1,"turn":1,"hash_ids":[]}
        ]}),
    ] {
        let workload = prepared(&config(dataset)).unwrap();
        assert_eq!(workload.summary().prompt_identity.length_only_tokens, 6);
        assert_eq!(workload.summary().prompt_identity.authored_tokens, 0);
        let request = first(workload);
        assert_eq!(request.prompt.ids.len(), 6);
        assert_eq!(
            request.prompt.provenance.identity,
            PromptIdentity::LengthOnly
        );
        assert!(
            matches!(request.prompt.provenance.source, PromptSource::Synthesized { scheme } if scheme == "embed-recorded-length-only")
        );
    }
}

#[test]
fn length_only_geometry_survives_prompt_reaching_endpoint_extras() {
    for endpoint in [
        json!({"type":"template","url":"http://127.0.0.1:9",
            "template":{"body":"{\"prompt\":\"fixed instructions\"}"}}),
        json!({"type":"messages","url":"http://127.0.0.1:9",
            "extra":{"system":[{"type":"text","text":"vendor rules"}]}}),
    ] {
        let mut document: serde_json::Value = serde_json::from_str(&config(json!({
            "type":"file", "format":"mooncake_trace", "sampling":"sequential",
            "records":[{"timestamp":0,"input_length":6,"output_length":1}]
        })))
        .unwrap();
        document["benchmark"]["endpoint"] = endpoint;
        let request = first(prepared(&document.to_string()).unwrap());
        assert_eq!(request.prompt.ids.len(), 6);
        assert_eq!(
            request.prompt.provenance.identity,
            PromptIdentity::LengthOnly
        );
        assert!(
            matches!(&request.prompt.provenance.source, PromptSource::Synthesized { scheme } if scheme == "embed-recorded-length-only")
        );
    }
}

#[test]
fn recorded_literal_text_remains_authored_under_hosted_trace_storage() {
    let doc = config(json!({
        "type":"file", "format":"mooncake_trace", "sampling":"sequential",
        "records":[{"timestamp":0,"text_input":"hello world","output_length":1}]
    }));
    let workload = prepared(&doc).unwrap();
    assert_eq!(workload.summary().prompt_identity.length_only_tokens, 0);
    let request = first(workload);
    assert_eq!(&*request.prompt.ids, &[15339, 1917]);
    assert_eq!(request.prompt.provenance.identity, PromptIdentity::Authored);
}

#[test]
fn trace_prompt_stays_compact_until_submit_and_retains_authored_length() {
    let doc = config(
        json!({"type":"file", "format":"mooncake_trace", "sampling":"sequential", "block_size":4, "records":[{"timestamp":0,"input_length":6,"output_length":1,"hash_ids":[42,17]}]}),
    );
    let workload = prepared(&doc).unwrap();
    assert_eq!(workload.summary().prompt_tokens, 6);
    let request = first(workload);
    assert_eq!(request.prompt.ids.len(), 6);
    assert_eq!(request.prompt.provenance.identity, PromptIdentity::Authored);
    assert!(
        matches!(request.prompt.provenance.source, PromptSource::TraceHashIds { block_tokens, .. } if block_tokens.get() == 4)
    );
}

#[test]
fn authored_hints_reach_both_inventory_and_engine_submission() {
    let doc = config(
        json!({"type":"file", "format":"single_turn", "sampling":"sequential", "records":[{"text":"hello", "output_length":1, "extra":{"preferred_dp_rank":3,"kv_hints":{"source_worker":4,"source_dp_rank":5},"priority":-2,"strict_priority":7,"policy_class":"gold"}}]}),
    );
    let workload = prepared(&doc).unwrap();
    let inventory = workload.summary().hints.clone();
    assert_eq!(inventory.preferred_ranks[&3].ordinal, 0);
    assert_eq!(inventory.effective_prefill_ranks[&3].ordinal, 0);
    assert_eq!(inventory.kv_source_ranks[&5].ordinal, 0);
    let request = first(workload);
    inventory.validate(&request.hints).unwrap();
    assert_eq!(request.hints.preferred_dp_rank, Some(3));
    assert_eq!(request.hints.kv_hints.unwrap().source_worker, 4);
    assert_eq!(request.hints.priority, -2);
    assert_eq!(request.hints.strict_priority, 7);
    assert_eq!(request.hints.policy_class.as_deref(), Some("gold"));
}

#[test]
fn prepared_scheduled_workload_completes_and_reconciles() {
    let doc = config(
        json!({"type":"file", "format":"single_turn", "sampling":"sequential", "records":[{"text":"hello", "output_length":1}]}),
    );
    let mut host = prepared(&doc)
        .unwrap()
        .participant(HostDisclosure {
            label: "completion proof".into(),
            facts: Default::default(),
        })
        .unwrap();
    let output = host
        .start(
            SimInstant::from_nanos(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let output = zero_delay_host(output, &mut host);
    assert_eq!(output.submits.len(), 1);
    let request = &output.submits[0];
    assert_eq!(request.max_output_tokens, 1);
    let at = SimInstant::from_nanos(6);
    let observations = [
        Observation::Token {
            id: request.id,
            at: SimInstant::from_nanos(5),
            token_id: 99,
        },
        Observation::Terminal {
            id: request.id,
            at,
            status: TerminalStatus::Completed,
            echo: TerminalEcho {
                arrival: SimInstant::from_nanos(0),
                input_tokens: request.prompt.ids.len() as u32,
            },
            usage: Usage::default(),
            cause: None,
        },
    ];
    let output2 = host
        .step(StepInput {
            now: at,
            observations: &observations,
            halt: None,
        })
        .unwrap();
    let output2 = zero_delay_host(output2, &mut host);
    assert!(output2.submits.is_empty());
    assert!(host.is_finished());
    let mut ledger = LedgerDigestBuilder::new();
    ledger
        .record(request.id, TerminalStatus::Completed, at, 1)
        .unwrap();
    let report = host
        .finish(
            ledger.finish(),
            EngineEvidence {
                format: "scripted".into(),
                body: json!({}),
            },
        )
        .unwrap_or_else(|failed| panic!("{:?}", failed.cause));
    assert_eq!(report.to_json()["ledger"]["submitted"], 1);
    assert_eq!(report.to_json()["records"][0]["output_tokens"], 1);
}

#[test]
fn missing_system_is_refused_not_labelled_authored() {
    let doc = config(
        json!({"type":"file","format":"single_turn","sampling":"sequential","system_prompt":"private prefix","records":[{"text":"hello","output_length":1}]}),
    );
    assert!(
        matches!(prepared(&doc), Err(EmbedError::Unsupported { what, .. }) if what.contains("conversation.system"))
    );
}

#[test]
fn missing_prior_context_is_refused_not_labelled_authored() {
    let doc = config(
        json!({"type":"file","format":"multi_turn","sampling":"sequential","context_mode":"deltas_without_responses","records":[{"turns":[{"text":"one","output_length":1},{"text":"two","output_length":1}]}]}),
    );
    assert!(
        matches!(prepared(&doc), Err(EmbedError::Unsupported { what, .. }) if what.contains("prior context"))
    );
}

#[test]
fn mmvu_video_format_is_refused_not_reported_as_image() {
    let doc = config(
        json!({"type":"file","format":"mmvu","path":"/nonexistent/video.jsonl","sampling":"sequential"}),
    );
    assert!(
        matches!(prepared(&doc), Err(EmbedError::Unsupported { what, why }) if what == "dataset format mmvu" && why.contains("video"))
    );
}

#[test]
fn corpus_width_override_reaches_the_expansion_not_only_the_summary() {
    let doc = config(
        json!({"type":"file","format":"mooncake_trace","sampling":"sequential","records":[{"timestamp":0,"input_length":6,"output_length":1,"hash_ids":[42,17]}]}),
    );
    let workload = prepare(
        AuthoredRun {
            config: ConfigSource::Text(&doc),
            overrides: RunOverrides {
                corpus_block_tokens: std::num::NonZeroU32::new(4),
                ..Default::default()
            },
        },
        &HostEnvironment::default(),
    )
    .unwrap();
    assert_eq!(workload.summary().corpus_block_tokens.unwrap().get(), 4);
    let request = first(workload);
    assert_eq!(request.prompt.ids.len(), 6);
    assert!(
        matches!(request.prompt.provenance.source, PromptSource::TraceHashIds { block_tokens, .. } if block_tokens.get() == 4)
    );
}

#[test]
fn ignored_transport_fields_are_authored_names_not_values_or_defaults() {
    let mut doc: serde_json::Value = serde_json::from_str(&config(json!({"type":"file","format":"single_turn","sampling":"sequential","records":[{"text":"hello","output_length":1}]}))).unwrap();
    doc["benchmark"]["endpoint"]["headers"] = json!({"X-Probe":"never-copy-this-value"});
    doc["benchmark"]["transport"] = json!({"type":"http"});
    let workload = prepared(&doc.to_string()).unwrap();
    assert_eq!(
        workload.summary().ignored_fields,
        vec![
            "benchmark.endpoint.headers",
            "benchmark.endpoint.url",
            "benchmark.transport"
        ]
    );
    assert!(
        !workload
            .summary()
            .ignored_fields
            .iter()
            .any(|name| name.contains("never-copy-this-value"))
    );
    let expected = workload.summary().ignored_fields.clone();
    let failed = workload
        .participant(HostDisclosure {
            label: "ignored-field stamp proof".into(),
            facts: Default::default(),
        })
        .unwrap()
        .abort(AbortCause::Host("stamp proof".into()), None);
    assert_eq!(
        failed.report.to_json()["stamp"]["ignored_conditions"],
        json!(expected)
    );
    // A normal HTTP endpoint remains mandatory even when transport defaults apply.
    doc["benchmark"]["endpoint"]
        .as_object_mut()
        .unwrap()
        .remove("headers");
    doc["benchmark"]
        .as_object_mut()
        .unwrap()
        .remove("transport");
    let workload = prepared(&doc.to_string()).unwrap();
    assert_eq!(
        workload.summary().ignored_fields,
        vec!["benchmark.endpoint.url"]
    );
}

#[test]
fn authored_api_key_is_named_in_summary_and_stamp_without_publishing_the_value() {
    const SECRET: &str = "a3b-fake-credential-never-publish";
    let mut doc: serde_json::Value = serde_json::from_str(&config(json!({
        "type":"file","format":"single_turn","sampling":"sequential",
        "records":[{"text":"hello","output_length":1}]
    })))
    .unwrap();
    doc["benchmark"]["endpoint"]["apiKey"] = json!(SECRET);
    let workload = prepared(&doc.to_string()).unwrap();
    let expected = vec!["benchmark.endpoint.apiKey", "benchmark.endpoint.url"];
    assert_eq!(workload.summary().ignored_fields, expected);
    assert!(!format!("{:?}", workload.summary()).contains(SECRET));
    let failed = workload
        .participant(HostDisclosure {
            label: "credential inventory proof".into(),
            facts: Default::default(),
        })
        .unwrap()
        .abort(AbortCause::Host("stamp proof".into()), None);
    assert_eq!(
        failed.report.to_json()["stamp"]["ignored_conditions"],
        json!(expected)
    );
    assert!(!failed.report.to_json().to_string().contains(SECRET));
    let root = tempfile::tempdir().unwrap();
    let bundle = root.path().join("failed");
    failed.report.write_artifacts(&bundle).unwrap();
    let published: serde_json::Value =
        serde_json::from_slice(&std::fs::read(bundle.join("failed-report.json")).unwrap()).unwrap();
    assert_eq!(published["stamp"]["ignored_conditions"], json!(expected));
    for entry in std::fs::read_dir(bundle).unwrap() {
        let bytes = std::fs::read(entry.unwrap().path()).unwrap();
        assert!(!String::from_utf8_lossy(&bytes).contains(SECRET));
    }
}

#[test]
fn ignored_auth_and_wire_options_are_named_not_silently_discarded() {
    let mut doc: serde_json::Value = serde_json::from_str(&config(json!({
        "type":"file","format":"single_turn","sampling":"sequential",
        "records":[{"text":"hello","output_length":1}]
    })))
    .unwrap();
    for (field, value) in [
        ("authType", json!("sigv4")),
        ("aws_region", json!("us-west-2")),
        ("aws_service", json!("sagemaker")),
        ("aws_profile", json!("a3b-ignored-profile")),
        ("extra", json!({"vendor_input":"a3b-private-extra"})),
        (
            "template",
            json!({"body":"a3b-private-template", "responseField":"text"}),
        ),
    ] {
        doc["benchmark"]["endpoint"][field] = value;
    }
    let workload = prepared(&doc.to_string()).unwrap();
    let expected = vec![
        "benchmark.endpoint.auth_type",
        "benchmark.endpoint.aws_profile",
        "benchmark.endpoint.aws_region",
        "benchmark.endpoint.aws_service",
        "benchmark.endpoint.extra",
        "benchmark.endpoint.template",
        "benchmark.endpoint.url",
    ];
    assert_eq!(workload.summary().ignored_fields, expected);
    let failed = workload
        .participant(HostDisclosure {
            label: "wire inventory proof".into(),
            facts: Default::default(),
        })
        .unwrap()
        .abort(AbortCause::Host("stamp proof".into()), None);
    let report = failed.report.to_json();
    assert_eq!(report["stamp"]["ignored_conditions"], json!(expected));
    for value in [
        "a3b-ignored-profile",
        "a3b-private-extra",
        "a3b-private-template",
    ] {
        assert!(!report.to_string().contains(value));
    }
}

#[test]
fn mooncake_top_level_priority_hints_reach_inventory_and_submission() {
    let doc = config(json!({
        "type":"file","format":"mooncake_trace","sampling":"sequential","block_size":4,
        "records":[{"request_id":"hinted-native-row","timestamp":0,"input_length":6,
            "output_length":1,"hash_ids":[42,17],"priority":-3,"strict_priority":7,"policy_class":"gold"}]
    }));
    let workload = prepared(&doc).unwrap();
    let inventory = workload.summary().hints.clone();
    let request = first(workload);
    println!("mooncake submitted hints={:?}", request.hints);
    assert_eq!(request.hints.priority, -3);
    assert_eq!(request.hints.strict_priority, 7);
    assert_eq!(request.hints.policy_class.as_deref(), Some("gold"));
    assert!(inventory.priorities.contains(&-3));
    assert!(inventory.strict_priorities.contains(&7));
    assert!(inventory.policy_classes.contains("gold"));
    inventory.validate(&request.hints).unwrap();
}

#[test]
fn mooncake_conflicting_top_level_and_extra_priority_is_refused_by_field_name() {
    let doc = config(json!({
        "type":"file","format":"mooncake_trace","sampling":"sequential","block_size":4,
        "records":[{"timestamp":0,"input_length":6,"output_length":1,"hash_ids":[42,17],
            "priority":-3,"extra":{"priority":5}}]
    }));
    let error = prepared(&doc)
        .err()
        .expect("conflicting authored priorities must refuse");
    assert!(
        matches!(&error, EmbedError::Unsupported { what, why }
        if what.contains("priority") && what.contains("record 0") && why.contains("conflicts")),
        "{error:?}"
    );
}

#[test]
fn mooncake_hosted_null_hints_are_absent_and_extra_authority_is_preserved() {
    let doc = config(
        json!({"type":"file","format":"mooncake_trace","sampling":"sequential",
        "records":[{"input_length":6,"output_length":1,"priority":null,
            "strict_priority":null,"policy_class":null,
            "extra":{"priority":5,"strict_priority":9,"policy_class":"extra"}}]}),
    );
    let request = first(prepared(&doc).unwrap());
    assert_eq!(request.hints.priority, 5);
    assert_eq!(request.hints.strict_priority, 9);
    assert_eq!(request.hints.policy_class.as_deref(), Some("extra"));
}

#[test]
fn mooncake_hosted_invalid_hints_refuse_by_field_and_row() {
    for (field, value) in [
        ("priority", json!(1.0)),
        ("priority", json!("abc")),
        ("priority", json!(2147483648_u64)),
        ("strict_priority", json!(-1)),
        ("strict_priority", json!(4294967296_u64)),
        ("policy_class", json!(7)),
    ] {
        let mut row = json!({"input_length":6,"output_length":1});
        row[field] = value;
        let doc = config(json!({"type":"file","format":"mooncake_trace","records":[row]}));
        let error = prepared(&doc).err().expect("hosted typing must refuse");
        let detail = format!("{error:?}");
        assert!(detail.contains(field) && detail.contains("0"), "{detail}");
    }
}

#[test]
fn mooncake_hosted_duplicate_hints_refuse_without_authored_values_in_diagnostics() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("duplicate.jsonl");
    std::fs::write(
        &path,
        b"{\"input_length\":6,\"output_length\":1,\"priority\":1,\"priority\":2}\n",
    )
    .unwrap();
    let doc = config(json!({"type":"file","format":"mooncake_trace","path":path}));
    let error = prepared(&doc).err().expect("hosted duplicate must refuse");
    let detail = format!("{error:?}");
    assert!(
        detail.contains("duplicate hosted scheduling hint priority")
            && detail.contains("duplicate.jsonl:1"),
        "{detail}"
    );
}

#[test]
fn mooncake_hosted_structural_synthesis_retains_hints_and_cannot_erase_type_errors() {
    for (priority, succeeds) in [(json!(-3), true), (json!("invalid"), false)] {
        let doc = config(
            json!({"type":"file","format":"mooncake_trace","block_size":4,
            "synthesis":{"speedup_ratio":2.0},
            "records":[{"timestamp":0,"input_length":6,"output_length":1,"hash_ids":[42,17],"priority":priority}]}),
        );
        if succeeds {
            assert_eq!(first(prepared(&doc).unwrap()).hints.priority, -3);
        } else {
            let error = prepared(&doc)
                .err()
                .expect("synthesis must not erase a deferred error");
            assert!(format!("{error:?}").contains("invalid hosted scheduling hint priority"));
        }
    }
}

#[test]
fn mooncake_hosted_hints_follow_reordering_and_distinct_prepared_snapshots() {
    for priorities in [[-3, 7], [7, -3]] {
        for reversed in [false, true] {
            // Identical prompt contents do not form a metadata join key.
            let mut rows = vec![
                json!({"session_id":"a","text_input":"same","output_length":1,"priority":priorities[0]}),
                json!({"session_id":"b","text_input":"same","output_length":1,"priority":priorities[1]}),
            ];
            if reversed {
                rows.reverse();
            }
            let doc = config(
                json!({"type":"file","format":"mooncake_trace","sampling":"sequential","records":rows}),
            );
            let workload = prepared(&doc).unwrap();
            let run = workload.resolved_run().run.clone();
            let corpus = crate::hosted::corpus::lower(&run, &HostEnvironment::default()).unwrap();
            let crate::hosted::plan::HostedDataset::Linear(input) = &corpus.plan.dataset else {
                panic!("linear")
            };
            assert_eq!(
                input.dataset.conversations()[0].session_id.as_str(),
                if reversed { "b" } else { "a" }
            );
            let prompts =
                crate::hosted::corpus::tokenize(&corpus, &run, &mut workload.summary().clone())
                    .unwrap();
            assert_eq!(prompts.get("a", 0).unwrap().hints.priority, priorities[0]);
            assert_eq!(prompts.get("b", 0).unwrap().hints.priority, priorities[1]);
        }
    }
}

#[test]
fn mooncake_hosted_filtered_rows_do_not_shift_hints_to_another_native_id() {
    let doc = config(
        json!({"type":"file","format":"mooncake_trace","sampling":"sequential",
        "records":[
            {"timestamp":0,"input_length":6,"output_length":1,"priority":-3},
            {"timestamp":10,"input_length":7,"output_length":1,"priority":7}
        ]}),
    );
    let workload = prepared(&doc).unwrap();
    let mut run = workload.resolved_run().run.clone();
    run.cfg.phases = Some(vec![
        serde_json::from_value(json!({"name":"profiling",
        "type":"fixed_schedule","auto_offset":true,"start_offset":5,
        "exclude_from_results":false,"seamless":false}))
        .unwrap(),
    ]);
    let corpus = crate::hosted::corpus::lower(&run, &HostEnvironment::default()).unwrap();
    let crate::hosted::plan::HostedDataset::Linear(input) = &corpus.plan.dataset else {
        panic!("linear")
    };
    assert_eq!(
        input.dataset.conversations().len(),
        1,
        "the first row must actually be filtered"
    );
    let id = input.dataset.conversations()[0].session_id.as_str();
    let prompts =
        crate::hosted::corpus::tokenize(&corpus, &run, &mut workload.summary().clone()).unwrap();
    assert_eq!(prompts.get(id, 0).unwrap().hints.priority, 7);
}

#[test]
fn mooncake_hosted_hint_snapshot_mismatch_is_a_typed_refusal() {
    let doc = config(json!({"type":"file","format":"mooncake_trace",
        "records":[{"text_input":"same","output_length":1,"priority":3}]}));
    let workload = prepared(&doc).unwrap();
    let run = workload.resolved_run().run.clone();
    let mut corpus = crate::hosted::corpus::lower(&run, &HostEnvironment::default()).unwrap();
    let crate::hosted::plan::HostedDataset::Linear(input) = &mut corpus.plan.dataset else {
        panic!("linear")
    };
    input.dataset = std::sync::Arc::new((*input.dataset).clone());
    let error = crate::hosted::corpus::tokenize(&corpus, &run, &mut workload.summary().clone())
        .err()
        .unwrap();
    assert!(matches!(error, EmbedError::Unsupported { what, .. }
        if what == "hosted scheduling hint dataset snapshot mismatch"));
}

#[test]
fn ordinary_scheduled_cache_bust_without_installed_markers_is_refused() {
    let doc = config(
        json!({"type":"synthetic","entries":1,"prompts":{"isl":8,"osl":1,"cache_bust":{"target":"system_prefix"}}}),
    );
    assert!(
        matches!(prepared(&doc), Err(EmbedError::Unsupported { what, .. }) if what == "ordinary scheduled cache_bust")
    );
}

#[test]
fn oversized_authored_length_is_a_named_refusal_before_participant_construction() {
    let limit = aiperf_workloads::dataset::loaders::agentic::DEFAULT_MAX_EXPANDED_TOKENS as u64;
    let doc = config(json!({
        "type":"file", "format":"mooncake_trace", "sampling":"sequential",
        "records":[{"timestamp":0,"input_length":limit + 1,"output_length":1}]
    }));
    let mut starts = 0;
    let result = prepared(&doc).map(|work| {
        starts += 1;
        first(work)
    });
    assert_eq!(starts, 0);
    assert!(matches!(result, Err(EmbedError::Unsupported { what, why })
        if what == "length-only prompt expansion" && why.contains("input_tokens")));
}

/// A raw payload whose message carries an image part never becomes an
/// authored text-only prompt: hosted preparation resolves no content from an
/// opaque payload, and a formatted body that does carry media is refused by
/// the renderer for want of encoder geometry (`render` unit tests).
#[test]
fn raw_payload_media_is_refused_not_rendered_as_text() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("payloads.jsonl");
    std::fs::write(
        &path,
        format!(
            "{}\n",
            json!({"model": "mock-model", "messages": [{"role": "user", "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": "https://example.invalid/i.png"}}
            ]}]})
        ),
    )
    .unwrap();
    let doc = json!({"schemaVersion":"2.0", "benchmark": {
        "model":"mock-model",
        "endpoint":{"type":"raw", "url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"cl100k_base"},
        "dataset":{"type":"file", "format":"raw_payload", "path":path, "sampling":"sequential"},
        "phases":{"type":"concurrency", "concurrency":1, "requests":1}
    }})
    .to_string();
    // The raw endpoint's extractor reads no text from an opaque payload, so
    // lowering refuses the prompt rather than accepting its text alone.
    let error = prepared(&doc)
        .err()
        .expect("an opaque media payload is refused");
    let EmbedError::Lowering(source) = &error else {
        panic!("{error:?}");
    };
    assert!(
        source
            .to_string()
            .contains("prompt has neither tokenizable content nor an authored length"),
        "{source}"
    );
}
