// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use super::*;
use {
    aiperf_core::endpoints::ChatEndpoint, aiperf_core::endpoints::CompletionsEndpoint,
    aiperf_core::endpoints::Endpoint,
};

#[cfg(feature = "remote-datasets")]
#[test]
fn remote_path_context_uses_the_acquisition_policy_endpoint() {
    let policy = AcquisitionPolicy::CacheOnly {
        hf_endpoint: "http://mirror.invalid".to_owned(),
        hf_hub_cache: None,
        remote_cache_dir: None,
    };
    let context = RemotePathContext::new(None, None, None, &policy);
    assert_eq!(context.hf_endpoint, "http://mirror.invalid");
}

#[test]
fn acquisition_policy_debug_redacts_endpoint_userinfo() {
    let policy = AcquisitionPolicy::CacheOnly {
        hf_endpoint: "https://user:secret@example.test".to_owned(),
        hf_hub_cache: None,
        remote_cache_dir: None,
    };
    let rendered = format!("{policy:?}");
    assert!(!rendered.contains("secret"), "{rendered}");
    assert!(rendered.contains("example.test"), "{rendered}");
}

#[test]
fn fixed_schedule_remote_record_requires_real_timing() {
    let directory = tempfile::tempdir().expect("timing fixture");
    let path = directory.path().join("trace.jsonl");
    std::fs::write(&path, "{\"input\":\"hello\"}\n").expect("timing-free record");
    let error =
        super::validate_fixed_schedule_remote_record(&path, Some("mooncake_trace"), "profiling")
            .expect_err("timing-free bytes must fail");
    assert!(error.to_string().contains("no timing data"));
}

#[test]
fn prepared_truncation_resolution_honors_the_authored_custom_file_format() {
    assert!(resolve_end_conversation_on_truncation(
        None,
        None,
        Some("speed_bench_qualitative"),
    ));
    assert!(!resolve_end_conversation_on_truncation(
        Some(false),
        None,
        Some("speed_bench_qualitative"),
    ));
    assert!(!resolve_end_conversation_on_truncation(None, None, None));
    assert!(!resolve_end_conversation_on_truncation(
        None,
        None,
        Some("multi_turn"),
    ));
}

#[test]
fn scheduled_cache_bust_policy_is_typed_and_rejects_unknown_targets() {
    use aiperf_core::model::exchange::cache_bust::CacheBustTarget;

    assert_eq!(scheduled_cache_bust_target(None).unwrap(), None);
    assert_eq!(scheduled_cache_bust_target(Some("none")).unwrap(), None);
    for (name, expected) in [
        ("system_prefix", CacheBustTarget::SystemPrefix),
        ("system_suffix", CacheBustTarget::SystemSuffix),
        ("first_turn_prefix", CacheBustTarget::FirstTurnPrefix),
        ("first_turn_suffix", CacheBustTarget::FirstTurnSuffix),
        (
            "warmup_isolation_system",
            CacheBustTarget::WarmupIsolationSystem,
        ),
        (
            "warmup_isolation_first_turn",
            CacheBustTarget::WarmupIsolationFirstTurn,
        ),
    ] {
        assert_eq!(
            scheduled_cache_bust_target(Some(name)).unwrap(),
            Some(expected)
        );
    }
    assert!(scheduled_cache_bust_target(Some("unknown_target")).is_err());
}

#[test]
fn inputs_skip_matches_detected_python_dataset_types() {
    for format in [
        "mooncake_trace",
        "bailian_trace",
        "burst_gpt_trace",
        "sagemaker_data_capture",
        "raw_payload",
        "inputs_json",
        "weka_trace",
        "tracelab",
        "baseten_trace",
    ] {
        assert!(skips_inputs_json(format, None), "{format}");
    }
    for format in ["multi_turn", "single_turn", "hf", "synthetic"] {
        assert!(!skips_inputs_json(format, None), "{format}");
    }
    assert!(skips_inputs_json("hf", Some("weka_hf")));
    assert!(skips_inputs_json(
        "hf",
        Some("semianalysis_cc_traces_weka_062126")
    ));
    assert!(!skips_inputs_json(
        "hf",
        Some("semianalysis_cc_traces_other")
    ));
}

#[test]
fn strict_dataset_boundary_validates_system_prompt_capability_and_shape() {
    use aiperf_core::endpoints::EndpointFactory;

    validate_system_prompt_endpoint(Some("exact"), ChatEndpoint.descriptor()).unwrap();
    let kserve = aiperf_core::endpoints::KServeChatFactory.descriptor();
    validate_system_prompt_endpoint(Some("exact"), kserve).unwrap();
    assert!(validate_system_prompt_endpoint(Some("  "), kserve).is_err());
    let error = validate_system_prompt_endpoint(Some("exact"), CompletionsEndpoint.descriptor())
        .unwrap_err()
        .to_string();
    assert!(error.contains("would never reach the wire"), "{error}");
    let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
    let mut supported: Vec<_> = registry
        .canonical_ids()
        .filter_map(|id| {
            let descriptor = registry.resolve_factory(id).unwrap().descriptor();
            descriptor
                .consumes_system_message()
                .then_some(descriptor.id)
        })
        .collect();
    supported.sort_unstable();
    assert!(
        error.ends_with(&format!(
            "supported endpoint types: {}",
            supported.join(", ")
        )),
        "{error}"
    );

    for prefix_prompts in [
        serde_json::json!({"shared_system_length": 4}),
        serde_json::json!({"pool_size": 2, "length": 4}),
    ] {
        let SyntheticDatasetInput::Synthetic(spec) =
            serde_json::from_value(serde_json::json!({"prompts": {"batch_size": 1, "isl": {"mean": 550.0, "stddev": 0.0}, "random_corpus_style": "vllm"}, "sampling": "sequential", "turn_delay_ratio": 1.0,
                "type": "synthetic",
                "system_prompt": "exact",
                "entries": 1,
                "prefix_prompts": prefix_prompts,
                "turns": {"value": 1.0},
                "turn_delay_ms": {"value": 0.0}
            }))
            .unwrap();
        let error = validate_synthetic_system_prompt(&spec)
            .unwrap_err()
            .to_string();
        assert!(error.contains("mutually exclusive"), "{error}");
    }
}

#[test]
fn strict_dataset_boundary_accepts_verbatim_warmup_system_and_user_context() {
    let SyntheticDatasetInput::Synthetic(spec) = serde_json::from_value(
        serde_json::json!({"sampling": "sequential", "turn_delay_ratio": 1.0,
            "type": "synthetic",
            "system_prompt": "exact",
            "entries": 1,
            "prompts": {
                "cache_bust": {"target": "warmup_isolation_system"}
            },
            "prefix_prompts": {"user_context_length": 4},
            "turns": {"value": 1.0},
            "turn_delay_ms": {"value": 0.0}
        }),
    )
    .unwrap();
    validate_synthetic_system_prompt(&spec).unwrap();

    let SyntheticDatasetInput::Synthetic(without_system) = serde_json::from_value(
        serde_json::json!({"sampling": "sequential", "turn_delay_ratio": 1.0,
            "type": "synthetic",
            "entries": 1,
            "prompts": {
                "cache_bust": {"target": "warmup_isolation_system"}
            },
            "turns": {"value": 1.0},
            "turn_delay_ms": {"value": 0.0}
        }),
    )
    .unwrap();
    let error = validate_synthetic_system_prompt(&without_system)
        .unwrap_err()
        .to_string();
    assert!(error.contains("requires a shared system prompt"), "{error}");
}

#[test]
fn distribution_spec_decodes_under_arbitrary_precision() {
    // Numeric variants must decode with workspace-wide `arbitrary_precision`.
    let fixed: DistributionSpec = serde_json::from_str(r#"{"value":256.0}"#).unwrap();
    assert!(matches!(fixed, DistributionSpec::Fixed(spec) if spec.value == 256.0));
    let normal: DistributionSpec = serde_json::from_str(r#"{"mean":256.0,"stddev":0.0}"#).unwrap();
    assert!(matches!(normal, DistributionSpec::Normal(_)));
    let lognormal: DistributionSpec = serde_json::from_str(r#"{"mean":2.0,"median":1.5}"#).unwrap();
    assert!(matches!(lognormal, DistributionSpec::LogNormal(_)));

    let SyntheticDatasetInput::Synthetic(spec) = serde_json::from_str(
        r#"{"turn_delay_ratio": 1.0, "type":"synthetic","entries":1,"sampling":"sequential",
            "prompts":{"isl":{"mean":256.0,"stddev":0.0},"osl":{"value":8.0}},
            "turns":{"value":1.0},"turn_delay_ms":{"value":0.0}}"#,
    )
    .unwrap();
    assert_eq!(spec.entries, 1);
    assert!(matches!(spec.turns, DistributionSpec::Fixed(_)));
}

#[test]
fn synthetic_prompt_corpus_decodes_from_protocol_v2() {
    let SyntheticDatasetInput::Synthetic(spec) = serde_json::from_str(
        r#"{"turn_delay_ratio": 1.0, "type":"synthetic","entries":1,"sampling":"sequential",
            "prompts":{"isl":{"mean":256.0,"stddev":0.0},"corpus":"coding"},
            "turns":{"value":1.0},"turn_delay_ms":{"value":0.0}}"#,
    )
    .unwrap();
    assert_eq!(
        spec.prompts
            .as_ref()
            .and_then(|prompts| prompts.corpus.as_deref()),
        Some("coding")
    );
}

#[test]
fn synthetic_random_range_ratio_decodes_scalar_and_split_protocol_v2() {
    for (ratio, style, expected) in [
        (
            "0.3",
            "sglang",
            aiperf_core::config::model::random_range::RandomRangeRatioInput::Same(0.3),
        ),
        (
            r#"{"input":0.2,"output":0.4}"#,
            "vllm",
            aiperf_core::config::model::random_range::RandomRangeRatioInput::Split {
                input: 0.2,
                output: 0.4,
            },
        ),
    ] {
        let json = format!(
            r#"{{"turn_delay_ratio": 1.0, "type":"synthetic","entries":1,"sampling":"sequential","prompts":{{"isl":{{"value":100}},"osl":{{"value":20}},"corpus":"random","random_range_ratio":{ratio},"random_corpus_style":"{style}"}},"turns":{{"value":1}},"turn_delay_ms":{{"value":0}}}}"#
        );
        let SyntheticDatasetInput::Synthetic(spec) = serde_json::from_str(&json).unwrap();
        let prompts = spec.prompts.unwrap();
        assert_eq!(prompts.random_range_ratio, Some(expected));
        assert_eq!(
            prompts.random_corpus_style,
            if style == "sglang" {
                aiperf_core::config::model::random_range::RandomCorpusStyle::Sglang
            } else {
                aiperf_core::config::model::random_range::RandomCorpusStyle::Vllm
            }
        );
    }
}

/// Inline records keep their exact authored JSON text through the spec
/// decode; identifiers beyond the 64-bit JSON number domain are never
/// rounded through `f64` (the typed compiler decode refuses them
/// instead). The decode goes through the owning helper: serde's
/// internally tagged `Content` buffering cannot carry the raw `records`
/// token, so the member is probed and re-attached around the `Value` hop.
#[test]
fn file_dataset_records_retain_exact_authored_text() {
    let raw = RawValue::from_string(
        r#"{"type":"file","format":"dag_jsonl",
            "records":[{"session_id":"s","hash":18446744073709551616}]}"#
            .to_owned(),
    )
    .expect("valid raw JSON");
    let spec = decode_file_dataset_spec(&raw).expect("file dataset spec decodes");
    let records = spec.records.expect("records retained");
    assert_eq!(
        records.get(),
        r#"[{"session_id":"s","hash":18446744073709551616}]"#,
        "wide identifier lexeme survives verbatim"
    );
}

#[test]
fn file_prompt_corpus_decodes_from_protocol_v2() {
    let raw = RawValue::from_string(
        r#"{"type":"file","format":"mooncake_trace",
            "records":[{"input_length":16,"output_length":4}],
            "prompts":{"corpus":"random"}}"#
            .to_owned(),
    )
    .expect("valid raw JSON");
    let spec = decode_file_dataset_spec(&raw).expect("file dataset spec decodes");
    assert_eq!(
        spec.prompts
            .as_ref()
            .and_then(|prompts| prompts.corpus.as_deref()),
        Some("random")
    );
    assert_eq!(
        spec.records.expect("records retained").get(),
        r#"[{"input_length":16,"output_length":4}]"#,
        "ordinary in-domain records keep their exact text"
    );
}

#[test]
fn file_dataset_null_records_decode_to_none() {
    // An explicit `null` member is the `Option` field's absent value, not the
    // literal `null` text; retaining it would make the adapter treat the
    // source as records-backed.
    let raw = RawValue::from_string(
        r#"{"type":"file","format":"single_turn","path":"/tmp/rows.jsonl","records":null}"#
            .to_owned(),
    )
    .expect("valid raw JSON");
    let spec = decode_file_dataset_spec(&raw).expect("file dataset spec decodes");
    assert!(spec.records.is_none(), "null records decode to None");
    assert_eq!(
        spec.path.as_deref(),
        Some(std::path::Path::new("/tmp/rows.jsonl"))
    );
}

#[test]
fn file_dataset_duplicate_records_keep_last_member() {
    // Last-wins matches the `Value` map the typed decode reads.
    let raw = RawValue::from_string(
        r#"{"type":"file","format":"single_turn",
            "records":[{"session_id":"first"}],
            "records":[{"session_id":"second"}]}"#
            .to_owned(),
    )
    .expect("valid raw JSON");
    let spec = decode_file_dataset_spec(&raw).expect("file dataset spec decodes");
    assert_eq!(
        spec.records.expect("records retained").get(),
        r#"[{"session_id":"second"}]"#
    );
}

#[test]
fn public_prompt_corpus_decodes_from_protocol_v2() {
    let PublicDatasetInput::Public(spec) = serde_json::from_str(
        r#"{"type":"public","name":"sharegpt","format":"sharegpt",
            "source":{"type":"url","url":"https://example.invalid/sharegpt.jsonl"},
            "prompts":{"corpus":"coding"}}"#,
    )
    .unwrap();
    assert_eq!(
        spec.prompts
            .as_ref()
            .and_then(|prompts| prompts.corpus.as_deref()),
        Some("coding")
    );
}

#[test]
fn discriminator_decode_skips_adapter_fields_without_retaining_them() {
    assert_eq!(
        std::mem::size_of::<DatasetInputIdentity>(),
        std::mem::size_of::<String>(),
        "the selector DTO must retain only its discriminator"
    );
    let identity: DatasetInputIdentity = serde_json::from_value(
        serde_json::json!({"sampling": "sequential", "turn_delay_ratio": 1.0,
            "type": "synthetic",
            "entries": 1,
            "prompts": {
                "opaque": "x".repeat(1 << 20),
                "isl": {"value": 8.0}
            }
        }),
    )
    .unwrap();

    assert_eq!(identity.source_type, "synthetic");
}

#[test]
fn trace_synthesis_carries_tstar_and_warmup_knobs() {
    let spec: TraceSynthesisSpec = serde_json::from_str(
        r#"{
            "speedup_ratio": 1.0,
            "prefix_len_multiplier": 1.0,
            "prefix_root_multiplier": 1,
            "prompt_len_multiplier": 1.0,
            "output_len_multiplier": 1.0,
            "trajectory_start_min_ratio": 0.25,
            "trajectory_start_max_ratio": 0.75,
            "t_star_random_seed": 4242
        }"#,
    )
    .unwrap();
    assert_eq!(spec.trajectory_start_min_ratio, Some(0.25));
    assert_eq!(spec.trajectory_start_max_ratio, Some(0.75));
    assert_eq!(spec.t_star_random_seed, 4242);
    assert_eq!(spec.idle_gap_cap_seconds, None);
}

#[test]
fn trace_synthesis_tstar_knobs_default_to_disabled() {
    let spec: TraceSynthesisSpec = serde_json::from_str(
        r#"{
            "speedup_ratio": 1.0,
            "prefix_len_multiplier": 1.0,
            "prefix_root_multiplier": 1,
            "prompt_len_multiplier": 1.0,
            "output_len_multiplier": 1.0
        }"#,
    )
    .unwrap();
    // Unauthored, and the graph doors lower the pair to the
    // `[0.0, 0.0]` sentinel (`graph_input.rs`).
    assert_eq!(spec.trajectory_start_min_ratio, None);
    assert_eq!(spec.trajectory_start_max_ratio, None);
    assert_eq!(spec.t_star_random_seed, 0);
}

/// A half-authored block must not report a bound the author never wrote:
/// the absent key decodes to `0.0`, so the refusal names the omission
/// rather than a `trajectory_start_max_ratio (0)` nobody typed.
#[test]
fn trace_synthesis_names_the_omitted_bound_of_a_half_authored_window() {
    let error = serde_json::from_str::<TraceSynthesisSpec>(
        r#"{
            "speedup_ratio": 1.0,
            "prefix_len_multiplier": 1.0,
            "prefix_root_multiplier": 1,
            "prompt_len_multiplier": 1.0,
            "output_len_multiplier": 1.0,
            "trajectory_start_min_ratio": 0.3
        }"#,
    )
    .err()
    .expect("a half-authored window must be refused");
    let text = error.to_string();
    assert!(text.contains("absent"), "{text}");
    assert!(!text.contains("trajectory_start_max_ratio (0)"), "{text}");
}

/// `TraceSynthesisSpec` decodes from an arbitrary `Deserializer`, not only
/// from JSON, and YAML can express `.nan`. The shared gate's range test
/// covers NaN, so it must reach the gate as an authored value.
#[test]
fn trace_synthesis_rejects_a_nan_trajectory_ratio() {
    let error = serde_yaml::from_str::<TraceSynthesisSpec>(
        "speedup_ratio: 1.0\n\
         prefix_len_multiplier: 1.0\n\
         prefix_root_multiplier: 1\n\
         prompt_len_multiplier: 1.0\n\
         output_len_multiplier: 1.0\n\
         trajectory_start_min_ratio: .nan\n\
         trajectory_start_max_ratio: 0.75\n",
    )
    .err()
    .expect("a NaN bound must be refused");
    assert!(
        error.to_string().contains("trajectory_start_min_ratio"),
        "expected the offending key to be named, got: {error}"
    );
}

#[test]
fn trace_synthesis_rejects_an_out_of_range_trajectory_ratio() {
    // Direct `--execute-v2` requests carry canonical configs, which never enter
    // the direct-run boundary, so the DTO boundary is the only gate between an
    // authored ratio and `WindowTStarSampler`.
    let Err(error) = serde_json::from_str::<TraceSynthesisSpec>(
        r#"{
            "speedup_ratio": 1.0,
            "prefix_len_multiplier": 1.0,
            "prefix_root_multiplier": 1,
            "prompt_len_multiplier": 1.0,
            "output_len_multiplier": 1.0,
            "trajectory_start_min_ratio": 0.25,
            "trajectory_start_max_ratio": 1.5
        }"#,
    ) else {
        panic!("an out-of-range ratio must be rejected at decode");
    };
    assert!(
        error.to_string().contains("trajectory_start_max_ratio"),
        "expected the offending key to be named, got: {error}"
    );
}

#[test]
fn trace_synthesis_rejects_a_transposed_trajectory_window() {
    let Err(error) = serde_json::from_str::<TraceSynthesisSpec>(
        r#"{
            "speedup_ratio": 1.0,
            "prefix_len_multiplier": 1.0,
            "prefix_root_multiplier": 1,
            "prompt_len_multiplier": 1.0,
            "output_len_multiplier": 1.0,
            "trajectory_start_min_ratio": 0.75,
            "trajectory_start_max_ratio": 0.25
        }"#,
    ) else {
        panic!("a transposed window must be rejected at decode");
    };
    assert!(
        error.to_string().contains("trajectory_start_min_ratio"),
        "expected the offending key to be named, got: {error}"
    );
}

#[test]
fn trace_synthesis_rejects_unknown_fields_with_tstar_present() {
    let result = serde_json::from_str::<TraceSynthesisSpec>(
        r#"{
            "speedup_ratio": 1.0,
            "prefix_len_multiplier": 1.0,
            "prefix_root_multiplier": 1,
            "prompt_len_multiplier": 1.0,
            "output_len_multiplier": 1.0,
            "trajectory_start_min_ratio": 0.25,
            "unknown_tstar_field": true
        }"#,
    );
    let Err(error) = result else {
        panic!("synthesis accepted an unknown field")
    };
    assert!(error.to_string().contains("unknown field"));
}

#[test]
fn resident_endpoint_binding_crosses_scheduled_worker_threads() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ResidentDatasetEndpointBinding>();
}

#[test]
fn selected_adapter_decode_remains_strict() {
    let result = serde_json::from_value::<SyntheticDatasetInput>(
        serde_json::json!({"prompts": {"batch_size": 1, "isl": {"mean": 550.0, "stddev": 0.0}, "random_corpus_style": "vllm"}, "sampling": "sequential", "turn_delay_ratio": 1.0,
            "type": "synthetic",
            "entries": 1,
            "unknown_policy": true
        }),
    );
    let Err(error) = result else {
        panic!("selected adapter accepted an unknown policy field")
    };

    assert!(error.to_string().contains("unknown field"));
}

// An endpoint whose descriptor sets `requires_inline_media` must
// inline remote http(s) image URLs into `data:` URLs at dataset build time,
// gated on the same endpoint metadata, even when the run did not opt into
// `prefetch_media_urls`. Endpoints without the flag keep URL passthrough
// unless prefetch is explicitly enabled.

/// Minimal valid PNG (1x1) test fixture.
const INLINE_MEDIA_TEST_PNG: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x04, 0x00, 0x00, 0x00, 0xb5, 0x1c, 0x0c,
    0x02, 0x00, 0x00, 0x00, 0x0b, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0x64, 0xf8, 0x0f, 0x00,
    0x01, 0x05, 0x01, 0x01, 0x27, 0x18, 0xe3, 0x66, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44,
    0xae, 0x42, 0x60, 0x82,
];

/// Serve the test PNG over loopback HTTP on a dedicated OS thread, returning
/// the bound address and a per-request hit counter. The prefetch resolver
/// blocks the calling (current-thread) runtime on its own fetcher thread, so
/// the server must live on a third thread; a co-located `tokio::spawn` would
/// deadlock the build.
fn spawn_inline_media_png_server() -> (std::net::SocketAddr, Arc<std::sync::atomic::AtomicUsize>) {
    use std::io::{Read, Write};
    use std::sync::atomic::AtomicUsize;

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let thread_hits = hits.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            // Consume the request head before responding so the client never
            // reads a response off a reset connection.
            let mut head = Vec::new();
            let mut byte = [0u8; 1];
            loop {
                match stream.read(&mut byte) {
                    Ok(0) => break,
                    Ok(_) => {
                        head.push(byte[0]);
                        if head.ends_with(b"\r\n\r\n") {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
            thread_hits.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: image/png\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                INLINE_MEDIA_TEST_PNG.len()
            );
            if stream.write_all(response.as_bytes()).is_err()
                || stream.write_all(INLINE_MEDIA_TEST_PNG).is_err()
            {
                break;
            }
        }
    });
    (address, hits)
}

#[tokio::test(flavor = "current_thread")]
async fn local_file_adapter_survives_without_remote_acquisition() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.jsonl");
    std::fs::write(&path, b"{\"text\":\"hello from a local dataset\"}\n").unwrap();
    let raw = RawValue::from_string(
        serde_json::json!({
            "type": "file", "format": "single_turn", "path": path,
        })
        .to_string(),
    )
    .unwrap();
    let registry = crate::input::dataset_builders::builtin_dataset_formats();
    let models: ModelsSpec = serde_json::from_value(serde_json::json!({
        "strategy": "round_robin", "items": [{"name": "test-model"}]
    }))
    .unwrap();
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
    let context =
        inline_media_test_context(&registry, &models, &tokenizer, ChatEndpoint.descriptor());
    let prepared = FileDatasetInputAdapter {
        acquisition: AcquisitionPolicy::default(),
    }
    .load(&raw, &context)
    .await
    .unwrap();
    assert_eq!(prepared.dataset.conversations().len(), 1);
}

#[cfg(not(feature = "remote-datasets"))]
#[tokio::test(flavor = "current_thread")]
async fn file_adapter_refuses_remote_before_loading_or_echoing_credentials() {
    let raw = RawValue::from_string(
        serde_json::json!({
            "type": "file", "format": "single_turn",
            "path": "https://example.invalid/data?token=secret-canary",
        })
        .to_string(),
    )
    .unwrap();
    let registry = crate::input::dataset_builders::builtin_dataset_formats();
    let models: ModelsSpec = serde_json::from_value(serde_json::json!({
        "strategy": "round_robin", "items": [{"name": "test-model"}]
    }))
    .unwrap();
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
    let context =
        inline_media_test_context(&registry, &models, &tokenizer, ChatEndpoint.descriptor());
    let error = match (FileDatasetInputAdapter {
        acquisition: AcquisitionPolicy::default(),
    })
    .load(&raw, &context)
    .await
    {
        Ok(_) => panic!("feature-disabled remote input must be refused"),
        Err(error) => error,
    };
    let message = format!("{error:#}");
    assert!(message.contains("remote-datasets"), "{message}");
    assert!(!message.contains("secret-canary"), "{message}");
    assert!(!message.contains("example.invalid"), "{message}");
}

fn inline_media_test_context<'a>(
    registry: &'a crate::dataset::loaders::LoaderRegistry,
    models: &'a ModelsSpec,
    tokenizer: &'a dyn TextTokenizer,
    endpoint_descriptor: &'static EndpointDescriptor,
) -> DatasetInputContext<'a> {
    DatasetInputContext {
        endpoint_extra: None,
        cancellation: None,
        dataset_formats: registry,
        models,
        run_rng_root: RngRoot::new(Some(1)),
        tokenizer,
        rankings: false,
        endpoint_descriptor,
        trace_prompt_storage: Arc::new(
            crate::dataset::loaders::compose::MaterializedTracePromptStorage,
        ),
        media_generator_factory: Arc::new(
            crate::dataset::synthesis::generator::NativeSyntheticMediaGeneratorFactory::default(),
        ),
        prompt_budget: Default::default(),
        trace_window: Default::default(),
        fixed_schedule_phase: None,
        profiling_request_cap: None,
        load_timing: None,
        media_resolver: None,
    }
}

/// Build a single-turn file dataset carrying `image_url` twice through the
/// production adapter seam and read back the stored wire values.
async fn build_image_dataset_wire_values(
    endpoint_descriptor: &'static EndpointDescriptor,
    image_url: &str,
    prefetch_media_urls: bool,
) -> Vec<String> {
    let source = serde_json::json!({
        "type": "file",
        "format": "single_turn",
        "prefetch_media_urls": prefetch_media_urls,
        "records": [{
            "session_id": "s",
            "streaming": false,
            "images": [image_url, image_url],
        }]
    });
    let raw = RawValue::from_string(source.to_string()).unwrap();
    let registry = crate::input::dataset_builders::builtin_dataset_formats();
    let models: ModelsSpec = serde_json::from_value(serde_json::json!({
        "strategy": "round_robin",
        "items": [{"name": "test-model"}]
    }))
    .unwrap();
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
    let context = inline_media_test_context(&registry, &models, &tokenizer, endpoint_descriptor);
    let prepared = FileDatasetInputAdapter {
        acquisition: AcquisitionPolicy::default(),
    }
    .load(&raw, &context)
    .await
    .unwrap();
    let dataset = prepared.dataset;
    let mut values = Vec::new();
    for conversation in dataset.conversations() {
        for turn in &conversation.turns {
            for group in &turn.content {
                assert_eq!(
                    group.kind,
                    aiperf_core::segment_store::MediaKind::Image,
                    "test dataset must carry only image content"
                );
                for handle in group.handles.iter().copied() {
                    let store = dataset.segments();
                    let node = store.node(handle).unwrap();
                    assert!(
                        matches!(
                            node.metadata,
                            aiperf_core::segment_store::segment::ContentMetadata::Media {
                                kind: aiperf_core::segment_store::MediaKind::Image
                            }
                        ),
                        "expected image media payload, got {node:?}"
                    );
                    let bytes = store.bytes(node.bytes.unwrap()).unwrap();
                    values.push(std::str::from_utf8(bytes).unwrap().to_string());
                }
            }
        }
    }
    values
}

#[tokio::test(flavor = "current_thread")]
async fn requires_inline_media_endpoint_inlines_remote_image_urls_without_prefetch() {
    let (address, hits) = spawn_inline_media_png_server();
    let image_url = format!("http://{address}/asset.png");

    let values = build_image_dataset_wire_values(
        aiperf_core::endpoints::ImageRetrievalEndpoint.descriptor(),
        &image_url,
        false,
    )
    .await;

    // Oracle parity: the endpoint requires inline media, so both occurrences
    // were replaced at build time and the single distinct URL was fetched
    // exactly once, before any dispatch.
    assert_eq!(values.len(), 2);
    for value in &values {
        assert!(
            value.starts_with("data:image/png;base64,"),
            "requires_inline_media endpoint must inline remote image URLs at \
             dataset build (oracle dataset_manager.py:979-980); got {value}"
        );
    }
    assert_eq!(values[0], values[1]);
    assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn unflagged_endpoint_preserves_remote_image_urls_without_prefetch() {
    let (address, hits) = spawn_inline_media_png_server();
    let image_url = format!("http://{address}/asset.png");

    let values =
        build_image_dataset_wire_values(ChatEndpoint.descriptor(), &image_url, false).await;

    assert_eq!(values, vec![image_url.clone(), image_url]);
    assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn prefetch_media_urls_inlines_remote_image_urls_for_unflagged_endpoint() {
    let (address, hits) = spawn_inline_media_png_server();
    let image_url = format!("http://{address}/asset.png");

    let values = build_image_dataset_wire_values(ChatEndpoint.descriptor(), &image_url, true).await;

    assert_eq!(values.len(), 2);
    for value in &values {
        assert!(
            value.starts_with("data:image/png;base64,"),
            "opt-in prefetch must inline remote image URLs; got {value}"
        );
    }
    assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 1);
}

/// A finite `dataset.osl` expected value above `u32` is refused by name, and
/// the ceiling itself is still accepted.
///
/// The **sampled** output-length path already refuses a draw above `u32`
/// (`TurnFinalizer::finalize_turn`'s `sampled output length … exceeds u32`),
/// and `synthesis.max_osl` is an `Option<u32>`. The expected-value fallback
/// that becomes the request's `max_completion_tokens` was bounded at
/// `usize::MAX as f64`, which is 64 bits on every supported target and so
/// never fired: `osl: 1e18` passed and became a 4-exabyte
/// `Vec::with_capacity` reservation.
#[test]
fn default_output_tokens_refuses_a_value_past_u32() {
    assert_eq!(
        checked_default_output_tokens(f64::from(u32::MAX), "dataset.osl")
            .expect("the u32 ceiling itself must still be accepted"),
        u32::MAX as usize,
    );

    let error = checked_default_output_tokens(f64::from(u32::MAX) + 1.0, "dataset.osl")
        .expect_err("u32::MAX + 1 tokens must be refused");
    assert!(error.to_string().contains("dataset.osl"), "{error}");
    assert!(error.to_string().contains("u32"), "{error}");

    let error = checked_default_output_tokens(1e18, "dataset.osl")
        .expect_err("1e18 tokens must be refused");
    assert!(
        error.to_string().contains("1000000000000000000"),
        "the diagnostic must name the offending value: {error}"
    );
}
