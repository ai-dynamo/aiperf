// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared segment errors preserve their diagnostics through `DatasetError`;
//! store-specific publication and archive errors map to dataset validation.
//! Invalid body budgets fail preparation before source and artifact effects.

use aiperf_core::config::model::{
    BenchmarkConfig, BenchmarkRun,
    dataset::{Dataset, FileDataset, Sampling},
    endpoint::Endpoint,
    models::{ModelItem, ModelStrategy, Models},
    phase::{Phase, PhaseCommon, PhaseKind, PhaseRole},
    runtime::Runtime,
    tokenizer::Tokenizer,
    transport::Transport,
};
use aiperf_core::model::exchange::endpoint::Handle;
use aiperf_core::segment_store::SegmentError;
use aiperf_engine::kernel::event_writer::Sequencer;
use aiperf_engine::runtime::application::{Application, EnvelopeV2, OperationV2};
use aiperf_workloads::dataset::error::DatasetError;

/// Shared error variants map to the same name and render identically.
#[test]
fn segment_error_converts_to_dataset_error_without_changing_the_message() {
    let handle = Handle::new(7);
    let cases: Vec<(SegmentError, DatasetError)> = vec![
        (
            SegmentError::UnknownHandle(handle),
            DatasetError::UnknownHandle(handle),
        ),
        (
            SegmentError::SegmentCapacityExceeded,
            DatasetError::SegmentCapacityExceeded,
        ),
        (
            SegmentError::PayloadKind {
                handle,
                expected: "message",
                actual: "text",
            },
            DatasetError::PayloadKind {
                handle,
                expected: "message",
                actual: "text",
            },
        ),
        (
            SegmentError::InvalidWire("bad".into()),
            DatasetError::InvalidWire("bad".into()),
        ),
        (
            SegmentError::MissingSplice("key".into()),
            DatasetError::MissingSplice("key".into()),
        ),
        (
            SegmentError::ReservedField("slot".into()),
            DatasetError::ReservedField("slot".into()),
        ),
        (
            SegmentError::Validation("why".into()),
            DatasetError::Validation("why".into()),
        ),
        (
            SegmentError::Environment(aiperf_core::env::EnvError::new(
                "AIPERF_BODY_MAX_SLICES",
                "invalid budget",
            )),
            DatasetError::Environment(aiperf_core::env::EnvError::new(
                "AIPERF_BODY_MAX_SLICES",
                "invalid budget",
            )),
        ),
    ];

    for (segment, dataset) in cases {
        let segment_rendering = segment.to_string();
        let converted = DatasetError::from(segment);
        assert_eq!(
            converted.to_string(),
            dataset.to_string(),
            "converted rendering diverged from the DatasetError it maps to",
        );
        assert_eq!(
            segment_rendering,
            dataset.to_string(),
            "SegmentError renders differently from its DatasetError counterpart",
        );
    }
}

#[test]
fn store_specific_errors_convert_to_dataset_validation() {
    for (segment, expected) in [
        (
            SegmentError::UnsealedChunk(7),
            "chunk 7 is not sealed; publish it before retaining shared bytes",
        ),
        (SegmentError::Archive("bad archive".into()), "bad archive"),
        (
            SegmentError::CatalogPoisoned,
            "segment catalog lock poisoned by a panicking writer",
        ),
    ] {
        let converted = DatasetError::from(segment);
        let DatasetError::Validation(message) = converted else {
            panic!("store-specific error must map to dataset validation");
        };
        assert_eq!(message, expected);
    }
}

#[test]
fn invalid_body_budget_rejects_preparation_before_source_tokenizer_and_artifacts() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::invalid_body_budget_rejects_preparation_before_source_tokenizer_and_artifacts"
        ),
        &[("AIPERF_BODY_MAX_SLICES", Some("0"))],
    ) {
        return;
    }

    let root = tempfile::tempdir().unwrap();
    let destination = root.path().join("must-not-exist");
    let missing_source = root.path().join("missing-mooncake.jsonl");
    let missing_tokenizer = root.path().join("missing-Kimi-K3-tokenizer");
    let run = BenchmarkRun {
        benchmark_id: "runtime-invalid-body-budget".into(),
        artifact_dir: destination.clone(),
        cli_command: None,
        label: String::new(),
        random_seed: None,
        planned_replay_traces: Default::default(),
        authored_corpus_bounds: None,
        sweep_id: None,
        trial: 0,
        variation: None,
        variables: Default::default(),
        cfg: BenchmarkConfig {
            models: Some(Models {
                strategy: ModelStrategy::RoundRobin,
                items: vec![ModelItem {
                    name: "mock-model".into(),
                    weight: None,
                    ..Default::default()
                }],
            }),
            endpoint: Some(Endpoint {
                streaming: true,
                ..Endpoint::materialized("chat", vec!["http://127.0.0.1:9".into()])
            }),
            tokenizer: Some(Tokenizer {
                name: Some(missing_tokenizer.to_string_lossy().into_owned()),
                revision: "main".into(),
                trust_remote_code: false,
                apply_chat_template: false,
                server_url: None,
                per_model: Default::default(),
            }),
            transport: Some(Transport::Http),
            runtime: Some(Runtime {
                workers: Some(1),
                ..Runtime::default()
            }),
            datasets: Some(vec![Dataset::File(FileDataset {
                system_prompt: None,
                context_mode: None,
                format: Some("mooncake_trace".into()),
                weka_nested_timestamp_basis: None,
                sampling: Sampling("sequential".into()),
                options: Default::default(),
                path: Some(missing_source.to_string_lossy().into_owned()),
                resolved_version: None,
                resolved_sha256: None,
                entries: None,
                random_seed: None,
                osl: None,
                prompts: None,
                records: None,
                synthesis: None,
                graph: None,
                cache_bust: None,
                prefetch_media_urls: false,
                end_conversation_on_truncation: None,
            })]),
            phases: Some(vec![Phase {
                common: PhaseCommon {
                    name: "profiling".into(),
                    kind: Some(PhaseRole::Profiling),
                    exclude_from_results: false,
                    seamless: false,
                    requests: Some(1),
                    sessions: None,
                    duration: None,
                    prefill_concurrency: None,
                    grace_period: None,
                    concurrency_ramp: None,
                    prefill_ramp: None,
                    rate_ramp: None,
                    cancellation: None,
                    agentic_cache_warmup_duration: None,
                    warmup_requests_per_lane: None,
                    agentic_warmup_grace_period: None,
                    failed_request_threshold: None,
                    timing_mode: None,
                    adaptive_scale: None,
                    rate_series: None,
                },
                kind: PhaseKind::Concurrency { concurrency: 1 },
            }]),
            ..BenchmarkConfig::default()
        },
    };
    let app = Application::stock(format!("blake3:{}", "a".repeat(64))).unwrap();
    let sequencer = Sequencer::new();
    let validation = app.handle_v2(
        EnvelopeV2 {
            protocol_version: 2,
            operation: OperationV2::Validate,
            run: run.clone(),
        },
        &sequencer,
        None,
    );
    assert_eq!(validation.exit_code, 0, "{:?}", validation.response);
    let validation = serde_json::to_value(validation.response).unwrap();
    assert_eq!(validation["event"], "run_validation");
    assert_eq!(validation["success"], true);
    assert!(!destination.exists());

    let result = app.handle_v2(
        EnvelopeV2 {
            protocol_version: 2,
            operation: OperationV2::Execute,
            run,
        },
        &sequencer,
        None,
    );
    assert_eq!(result.exit_code, 1, "{:?}", result.response);
    let terminal = serde_json::to_value(result.response).unwrap();
    assert_eq!(terminal["event"], "run_terminal");
    assert_eq!(terminal["outcome"], "failed");
    assert_eq!(terminal["success"], false);
    assert_eq!(terminal["stage"], "preparation");
    assert_eq!(terminal["errors"][0]["code"], "preparation_failed");
    let diagnostics = terminal.to_string();
    assert!(
        diagnostics.contains("AIPERF_BODY_MAX_SLICES"),
        "{diagnostics}"
    );
    for forbidden in [
        "invalid dataset:",
        "missing-mooncake.jsonl",
        "missing-Kimi-K3-tokenizer",
    ] {
        assert!(!diagnostics.contains(forbidden), "{diagnostics}");
    }
    assert!(
        !destination.exists(),
        "invalid startup setting created artifacts"
    );
}
