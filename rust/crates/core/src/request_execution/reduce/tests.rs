// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Owner-local unit controls.

use super::*;
use crate::model::exchange::dispatch::ReplayTerminalStatus;
use crate::model::exchange::endpoint_models::VideoResponseData;

struct NoopObserver;

impl RequestObserver for NoopObserver {
    fn on_arrival(&self, _: Uuid, _: i64, _: usize, _: usize) {}
    fn on_admit(&self, _: Uuid, _: i64, _: usize) {}
    fn on_token(&self, _: Uuid, _: i64) {}
    fn on_terminal(&self, _: Uuid, _: ReplayTerminalStatus) {}
}

#[test]
fn signed_frame_stamps_survive_endpoint_timestamp_projection() {
    #[derive(Default)]
    struct Recorder(std::cell::RefCell<Vec<i64>>);
    impl RequestObserver for Recorder {
        fn on_arrival(&self, _: Uuid, _: i64, _: usize, _: usize) {}
        fn on_admit(&self, _: Uuid, _: i64, _: usize) {}
        fn on_token(&self, _: Uuid, at_ns: i64) {
            self.0.borrow_mut().push(at_ns);
        }
        fn on_terminal(&self, _: Uuid, _: ReplayTerminalStatus) {}
    }
    let observer = Recorder::default();
    let first = Cell::new(None);
    let released = Cell::new(false);
    let relative = |ns| ns;
    let on_first = |ns| first.set(Some(ns));
    let emitter = TokenEmitter {
        uuid: Uuid::nil(),
        produces_tokens: true,
        start_ns: -7_000_000,
        obs: &observer,
        to_relative_ns: &relative,
        first_token_released: &released,
        on_first_token: &on_first,
    };
    let parsed = ParsedResponse {
        // The endpoint DTO cannot represent the negative transport stamp.
        perf_ns: 0,
        data: Some(ResponseData::Text {
            text: "x".to_owned(),
        }),
        ..Default::default()
    };
    let mut text = String::new();
    let mut metadata = ModelResponseMetadata::default();
    let mut metrics = ObservedEndpointMetrics::default();
    let mut usage = ObservedUsage::default();
    for at_ns in [-4_000_000, -3_000_000, -2_000_000, -1_000_000] {
        assert_eq!(
            reduce_parsed_response(
                &parsed,
                at_ns,
                &emitter,
                EndpointReduceAccumulators {
                    response_text: &mut text,
                    model_response: &mut metadata,
                    endpoint_metrics: &mut metrics,
                    observed_usage: &mut usage,
                    capture_first_content_chunk_usage: false,
                }
            ),
            FrameKind::TokenEmission
        );
    }
    assert_eq!(first.get(), Some(3_000_000));
    assert_eq!(
        *observer.0.borrow(),
        [-4_000_000, -3_000_000, -2_000_000, -1_000_000]
    );
    assert_eq!(text, "xxxx");
}

fn reduce_usage_sequence(capture_first_content_chunk_usage: bool) -> ObservedUsage {
    let responses = [
        ParsedResponse {
            perf_ns: 1,
            data: None,
            usage: Some(serde_json::json!({"completion_tokens": 1})),
            sources: None,
            ..Default::default()
        },
        ParsedResponse {
            perf_ns: 2,
            data: Some(ResponseData::Text {
                text: String::new(),
            }),
            usage: Some(serde_json::json!({"completion_tokens": 2})),
            sources: None,
            ..Default::default()
        },
        ParsedResponse {
            perf_ns: 3,
            data: Some(ResponseData::Reasoning {
                content: None,
                reasoning: "first content".to_owned(),
            }),
            usage: Some(serde_json::json!({"completion_tokens": 3})),
            sources: None,
            ..Default::default()
        },
        ParsedResponse {
            perf_ns: 4,
            data: Some(ResponseData::Text {
                text: "later content".to_owned(),
            }),
            usage: Some(serde_json::json!({"completion_tokens": 7})),
            sources: None,
            ..Default::default()
        },
    ];
    let observer = NoopObserver;
    let first_token_released = Cell::new(false);
    let to_relative_ns = |ns| ns;
    let on_first_token = |_| {};
    let emitter = TokenEmitter {
        uuid: Uuid::nil(),
        produces_tokens: true,
        start_ns: 0,
        obs: &observer,
        to_relative_ns: &to_relative_ns,
        first_token_released: &first_token_released,
        on_first_token: &on_first_token,
    };
    let mut response_text = String::new();
    let mut model_response = ModelResponseMetadata::default();
    let mut endpoint_metrics = ObservedEndpointMetrics::default();
    let mut observed_usage = ObservedUsage::default();
    for response in &responses {
        reduce_parsed_response(
            response,
            i64::try_from(response.perf_ns).expect("fixture timestamp"),
            &emitter,
            EndpointReduceAccumulators {
                response_text: &mut response_text,
                model_response: &mut model_response,
                endpoint_metrics: &mut endpoint_metrics,
                observed_usage: &mut observed_usage,
                capture_first_content_chunk_usage,
            },
        );
    }
    observed_usage
}

#[test]
fn reduction_captures_first_meaningful_content_usage_once() {
    let observed = reduce_usage_sequence(true);
    assert_eq!(observed.first_content_chunk_tokens, Some(3));
    assert_eq!(observed.completion_tokens, Some(7));
}

#[test]
fn opted_in_empty_frame_usage_latches_as_the_first_content_chunk() {
    let empty = ParsedResponse {
        data: Some(ResponseData::Text {
            text: String::new(),
        }),
        usage: Some(serde_json::json!({"completion_tokens": 0})),
        ..Default::default()
    };
    let real = ParsedResponse {
        data: Some(ResponseData::Text { text: "ab".into() }),
        usage: Some(serde_json::json!({"completion_tokens": 3})),
        ..Default::default()
    };

    let mut observed = ObservedUsage::default();
    capture_first_content_chunk_usage(&empty, true, &mut observed);
    assert!(
        !observed.first_content_chunk_usage_seen,
        "the generic capture still skips a token-free frame"
    );
    capture_opted_in_empty_frame_usage(&empty, true, &mut observed);
    capture_first_content_chunk_usage(&real, true, &mut observed);
    assert_eq!(
        observed.first_content_chunk_tokens,
        Some(0),
        "the oracle latches the empty chunk that set TTFT; the retained usage is 0, and the explicit-empty divisor overrides it with the whole OSL"
    );

    let mut disabled = ObservedUsage::default();
    capture_opted_in_empty_frame_usage(&empty, false, &mut disabled);
    assert!(!disabled.first_content_chunk_usage_seen);

    let mut non_empty = ObservedUsage::default();
    capture_opted_in_empty_frame_usage(&real, true, &mut non_empty);
    assert!(
        !non_empty.first_content_chunk_usage_seen,
        "only an explicit empty frame takes the opt-in latch"
    );
}

#[test]
fn execution_parity_first_nonempty_content_usage_latches_an_absent_completion_count() {
    let mut observed = ObservedUsage::default();
    let content = || Some(ResponseData::Text { text: "x".into() });
    for usage in [None, Some(serde_json::json!({}))] {
        capture_first_content_chunk_usage(
            &ParsedResponse {
                data: content(),
                usage,
                ..Default::default()
            },
            true,
            &mut observed,
        );
    }
    capture_first_content_chunk_usage(
        &ParsedResponse {
            data: content(),
            usage: Some(serde_json::json!({"prompt_tokens": 4})),
            ..Default::default()
        },
        true,
        &mut observed,
    );
    capture_first_content_chunk_usage(
        &ParsedResponse {
            data: content(),
            usage: Some(serde_json::json!({"completion_tokens": 3})),
            ..Default::default()
        },
        true,
        &mut observed,
    );
    assert_eq!(
        observed.first_content_chunk_tokens, None,
        "the first nonempty content usage lacks completion_tokens; later cumulative usage must not replace that absence"
    );
}

#[test]
fn reduction_does_not_capture_first_content_usage_without_opt_in() {
    let observed = reduce_usage_sequence(false);
    assert_eq!(observed.first_content_chunk_tokens, None);
    assert_eq!(observed.completion_tokens, Some(7));
}

/// Matches Python's `find_last_non_empty_usage`: the last non-empty usage
/// object wins wholesale, with no per-field carry-forward from a richer
/// earlier chunk (`test_returns_last_chunk_even_when_earlier_were_richer`).
#[test]
fn absorb_usage_replaces_wholesale_last_non_empty_object_wins() {
    let mut observed = ObservedUsage::default();
    absorb_usage(
        &ParsedResponse {
            perf_ns: 1,
            usage: Some(serde_json::json!({
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "total_tokens": 150
            })),
            ..Default::default()
        },
        &mut observed,
    );
    absorb_usage(
        &ParsedResponse {
            perf_ns: 2,
            usage: Some(serde_json::json!({"prompt_tokens": 10})),
            ..Default::default()
        },
        &mut observed,
    );
    assert_eq!(observed.prompt_tokens, Some(10));
    assert_eq!(observed.completion_tokens, None);
    assert_eq!(observed.total_tokens, None);
}

/// Resolve one UsageView field as f64 (counts and audio seconds alike).
fn field_of(view: crate::model::exchange::usage::UsageView<'_>, key: &str) -> Option<f64> {
    match key {
        "prompt_tokens" => view.prompt_tokens().map(|v| v as f64),
        "completion_tokens" => view.completion_tokens().map(|v| v as f64),
        "total_tokens" => view.total_tokens().map(|v| v as f64),
        "reasoning_tokens" => view.reasoning_tokens().map(|v| v as f64),
        "prompt_cache_read_tokens" => view.prompt_cache_read_tokens().map(|v| v as f64),
        "prompt_cache_write_tokens" => view.prompt_cache_write_tokens().map(|v| v as f64),
        "prompt_cache_miss_tokens" => view.prompt_cache_miss_tokens().map(|v| v as f64),
        "prompt_audio_tokens" => view.prompt_audio_tokens().map(|v| v as f64),
        "completion_audio_tokens" => view.completion_audio_tokens().map(|v| v as f64),
        "accepted_prediction_tokens" => view.accepted_prediction_tokens().map(|v| v as f64),
        "rejected_prediction_tokens" => view.rejected_prediction_tokens().map(|v| v as f64),
        "tool_use_prompt_tokens" => view.tool_use_prompt_tokens().map(|v| v as f64),
        "prompt_audio_seconds" => view.prompt_audio_seconds(),
        other => panic!("unexpected field {other}"),
    }
}

/// Replay the oracle's walk-back golden (captured at the pinned
/// oracle 62510dc2b) through
/// `absorb_usage`: last non-empty usage wins, empty objects skipped.
#[test]
fn absorb_usage_matches_oracle_walkback_golden() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../core/tests/model/exchange/fixtures/usage_metrics_oracle.json"
    ))
    .unwrap();
    for row in fixture["walkback_rows"].as_array().unwrap() {
        let id = row["id"].as_str().unwrap();
        let mut observed = ObservedUsage::default();
        for (index, chunk) in row["chunks"].as_array().unwrap().iter().enumerate() {
            absorb_usage(
                &ParsedResponse {
                    perf_ns: index as u64,
                    usage: (!chunk.is_null()).then(|| chunk.clone()),
                    ..Default::default()
                },
                &mut observed,
            );
        }
        // Compare the COMPLETE normalized snapshot, not a subset: the
        // golden's `found` dict resolves through UsageView (the same
        // field normalization the ingest path uses).
        let found_value = row["found"]
            .as_object()
            .map(|f| serde_json::Value::Object(f.clone()));
        let view = found_value
            .as_ref()
            .and_then(crate::model::exchange::usage::UsageView::from_value);
        let expect = |key: &str| view.and_then(|v| field_of(v, key));
        let count = |v: Option<f64>| v.map(|v| v as usize);
        assert_eq!(
            observed.prompt_tokens,
            count(expect("prompt_tokens")),
            "{id}"
        );
        assert_eq!(
            observed.completion_tokens,
            count(expect("completion_tokens")),
            "{id}"
        );
        assert_eq!(observed.total_tokens, count(expect("total_tokens")), "{id}");
        assert_eq!(
            observed.reasoning_tokens,
            count(expect("reasoning_tokens")),
            "{id}"
        );
        assert_eq!(
            observed.prompt_cache_read_tokens,
            count(expect("prompt_cache_read_tokens")),
            "{id}"
        );
        assert_eq!(
            observed.prompt_cache_write_tokens,
            count(expect("prompt_cache_write_tokens")),
            "{id}"
        );
        assert_eq!(
            observed.prompt_cache_miss_tokens,
            count(expect("prompt_cache_miss_tokens")),
            "{id}"
        );
        assert_eq!(
            observed.prompt_audio_tokens,
            count(expect("prompt_audio_tokens")),
            "{id}"
        );
        assert_eq!(
            observed.completion_audio_tokens,
            count(expect("completion_audio_tokens")),
            "{id}"
        );
        assert_eq!(
            observed.accepted_prediction_tokens,
            count(expect("accepted_prediction_tokens")),
            "{id}"
        );
        assert_eq!(
            observed.rejected_prediction_tokens,
            count(expect("rejected_prediction_tokens")),
            "{id}"
        );
        assert_eq!(
            observed.tool_use_prompt_tokens,
            count(expect("tool_use_prompt_tokens")),
            "{id}"
        );
        assert_eq!(
            observed.prompt_audio_seconds,
            expect("prompt_audio_seconds"),
            "{id}"
        );
    }
}

/// An empty usage object (`{}`) is falsy in Python and skipped by
/// `find_last_non_empty_usage`; the earlier observed usage must survive.
#[test]
fn absorb_usage_skips_empty_usage_object() {
    let mut observed = ObservedUsage::default();
    absorb_usage(
        &ParsedResponse {
            perf_ns: 1,
            usage: Some(serde_json::json!({"prompt_tokens": 50})),
            ..Default::default()
        },
        &mut observed,
    );
    absorb_usage(
        &ParsedResponse {
            perf_ns: 2,
            usage: Some(serde_json::json!({})),
            ..Default::default()
        },
        &mut observed,
    );
    assert_eq!(observed.prompt_tokens, Some(50));
}

/// A provider that never reports a total-tokens synonym (Anthropic,
/// Cohere) must leave `total_tokens` absent rather than derived from
/// prompt + completion — Python's `total_tokens` never falls through to a
/// sum (`test_total_tokens_does_not_fall_through_to_sum`).
#[test]
fn absorb_usage_never_derives_total_tokens() {
    let mut observed = ObservedUsage::default();
    absorb_usage(
        &ParsedResponse {
            perf_ns: 1,
            usage: Some(serde_json::json!({
                "input_tokens": 100,
                "output_tokens": 50
            })),
            ..Default::default()
        },
        &mut observed,
    );
    assert_eq!(observed.prompt_tokens, Some(100));
    assert_eq!(observed.completion_tokens, Some(50));
    assert_eq!(observed.total_tokens, None);
}

/// A `return_token_ids` opener is retained purely to carry the prompt IDs.
/// Reduction must treat it as inert: no token, no text, no usage, and no
/// content signal to the caller.
#[test]
fn prompt_token_id_only_response_emits_no_observations() {
    struct PanicObserver;

    impl RequestObserver for PanicObserver {
        fn on_arrival(&self, _: Uuid, _: i64, _: usize, _: usize) {}
        fn on_admit(&self, _: Uuid, _: i64, _: usize) {}
        fn on_token(&self, _: Uuid, _: i64) {
            panic!("a prompt-token-id-only response must not emit a token");
        }
        fn on_terminal(&self, _: Uuid, _: ReplayTerminalStatus) {}
    }

    let parsed = ParsedResponse {
        perf_ns: 10,
        prompt_token_ids: Some(vec![11, 12]),
        ..Default::default()
    };
    let observer = PanicObserver;
    let to_relative_ns = |ns| ns;
    let first_token_released = Cell::new(false);
    let emitter = TokenEmitter {
        uuid: Uuid::nil(),
        produces_tokens: true,
        start_ns: 0,
        obs: &observer,
        to_relative_ns: &to_relative_ns,
        first_token_released: &first_token_released,
        on_first_token: &|_| panic!("a prompt-token-id-only response is not a first token"),
    };
    let mut response_text = String::new();
    let mut model_response = ModelResponseMetadata::default();
    let mut endpoint_metrics = ObservedEndpointMetrics::default();
    let mut observed_usage = ObservedUsage::default();

    let kind = reduce_parsed_response(
        &parsed,
        10,
        &emitter,
        EndpointReduceAccumulators {
            response_text: &mut response_text,
            model_response: &mut model_response,
            endpoint_metrics: &mut endpoint_metrics,
            observed_usage: &mut observed_usage,
            capture_first_content_chunk_usage: true,
        },
    );

    assert_eq!(kind, FrameKind::Null);
    assert!(response_text.is_empty());
    assert!(!first_token_released.get());
    assert_eq!(observed_usage, ObservedUsage::default());
    assert_eq!(endpoint_metrics, ObservedEndpointMetrics::default());
    // Retained for the artifact path only: prompt IDs get no count across
    // the observer seam and no metric.
    assert_eq!(model_response.prompt_token_ids, Some(vec![11, 12]));
}

/// vLLM's `return_token_ids` control-token chunk carries IDs with an empty
/// delta, so the parsed frame has neither `data` nor `usage`. The fold must
/// run before the `data` early return, and must emit nothing: the request's
/// text tokens are already observed on their own chunks.
#[test]
fn token_ids_only_response_reaches_the_fold_without_emitting_observations() {
    struct PanicObserver;

    impl RequestObserver for PanicObserver {
        fn on_arrival(&self, _: Uuid, _: i64, _: usize, _: usize) {}
        fn on_admit(&self, _: Uuid, _: i64, _: usize) {}
        fn on_token(&self, _: Uuid, _: i64) {
            panic!("a token-id-only response must not emit a token");
        }
        fn on_output_tokens(&self, _: Uuid, _: i64, _: u64) {
            panic!("token ids echoed alongside text must not be counted again");
        }
        fn on_classified_token(&self, _: Uuid, _: i64, _: ObservedTokenKind) {
            panic!("a token-id-only response carries no classified content");
        }
        fn on_terminal(&self, _: Uuid, _: ReplayTerminalStatus) {}
    }

    let parsed = ParsedResponse {
        perf_ns: 10,
        output_token_ids: Some(vec![7, 8]),
        ..Default::default()
    };
    let observer = PanicObserver;
    let to_relative_ns = |ns| ns;
    let first_token_released = Cell::new(false);
    let emitter = TokenEmitter {
        uuid: Uuid::nil(),
        produces_tokens: true,
        start_ns: 0,
        obs: &observer,
        to_relative_ns: &to_relative_ns,
        first_token_released: &first_token_released,
        on_first_token: &|_| panic!("a token-id-only response is not a first token"),
    };
    let mut response_text = String::new();
    let mut model_response = ModelResponseMetadata::default();
    let mut endpoint_metrics = ObservedEndpointMetrics::default();
    let mut observed_usage = ObservedUsage::default();

    let kind = reduce_parsed_response(
        &parsed,
        10,
        &emitter,
        EndpointReduceAccumulators {
            response_text: &mut response_text,
            model_response: &mut model_response,
            endpoint_metrics: &mut endpoint_metrics,
            observed_usage: &mut observed_usage,
            capture_first_content_chunk_usage: true,
        },
    );

    // IDs are content for terminal last-content accounting, even though
    // reduction intentionally emits no duplicate observer callback.
    assert_eq!(kind, FrameKind::TokenEmission);
    assert!(!first_token_released.get());
    assert_eq!(model_response.output_token_ids, Some(vec![7, 8]));
    assert_eq!(observed_usage.output_token_ids_count, Some(2));
}

/// Streamed text chunks that also echo their token IDs accumulate one
/// cumulative ID vector and one count, while the text channel keeps emitting
/// exactly one classified token per chunk.
#[test]
fn echoed_token_ids_accumulate_alongside_text_without_double_counting() {
    #[derive(Default)]
    struct ClassifiedCounter {
        classified: Cell<usize>,
    }

    impl RequestObserver for ClassifiedCounter {
        fn on_arrival(&self, _: Uuid, _: i64, _: usize, _: usize) {}
        fn on_admit(&self, _: Uuid, _: i64, _: usize) {}
        fn on_token(&self, _: Uuid, _: i64) {}
        fn on_output_tokens(&self, _: Uuid, _: i64, _: u64) {
            panic!("token ids echoed alongside text must not be counted again");
        }
        fn on_classified_token(&self, _: Uuid, _: i64, _: ObservedTokenKind) {
            self.classified.set(self.classified.get() + 1);
        }
        fn on_terminal(&self, _: Uuid, _: ReplayTerminalStatus) {}
    }

    let responses = [
        ParsedResponse {
            perf_ns: 1,
            data: Some(ResponseData::Text {
                text: "he".to_owned(),
            }),
            output_token_ids: Some(vec![1, 2]),
            prompt_token_ids: Some(vec![90, 91]),
            ..Default::default()
        },
        ParsedResponse {
            perf_ns: 2,
            data: Some(ResponseData::Text {
                text: "llo".to_owned(),
            }),
            output_token_ids: Some(vec![3]),
            ..Default::default()
        },
    ];
    let observer = ClassifiedCounter::default();
    let to_relative_ns = |ns| ns;
    let first_token_released = Cell::new(false);
    let on_first_token = |_| {};
    let emitter = TokenEmitter {
        uuid: Uuid::nil(),
        produces_tokens: true,
        start_ns: 0,
        obs: &observer,
        to_relative_ns: &to_relative_ns,
        first_token_released: &first_token_released,
        on_first_token: &on_first_token,
    };
    let mut response_text = String::new();
    let mut model_response = ModelResponseMetadata::default();
    let mut endpoint_metrics = ObservedEndpointMetrics::default();
    let mut observed_usage = ObservedUsage::default();
    for response in &responses {
        let kind = reduce_parsed_response(
            response,
            i64::try_from(response.perf_ns).expect("fixture timestamp"),
            &emitter,
            EndpointReduceAccumulators {
                response_text: &mut response_text,
                model_response: &mut model_response,
                endpoint_metrics: &mut endpoint_metrics,
                observed_usage: &mut observed_usage,
                capture_first_content_chunk_usage: false,
            },
        );
        assert_ne!(kind, FrameKind::Null);
    }

    assert_eq!(response_text, "hello");
    assert_eq!(model_response.output_token_ids, Some(vec![1, 2, 3]));
    assert_eq!(model_response.prompt_token_ids, Some(vec![90, 91]));
    assert_eq!(observed_usage.output_token_ids_count, Some(3));
    assert_eq!(observer.classified.get(), 2);
}

#[test]
fn usage_absorption_retains_extended_endpoint_facts() {
    let parsed = ParsedResponse {
        perf_ns: 1,
        data: None,
        usage: Some(serde_json::json!({
            "prompt_tokens_details": {"audio_tokens": 2},
            "completion_tokens_details": {
                "audio_tokens": 3,
                "accepted_prediction_tokens": 4,
                "rejected_prediction_tokens": 5
            },
            "toolUsePromptTokenCount": 6,
            "prompt_audio_seconds": 1.5
        })),
        sources: None,
        ..Default::default()
    };
    let mut observed = ObservedUsage::default();
    absorb_usage(&parsed, &mut observed);

    assert_eq!(observed.prompt_audio_tokens, Some(2));
    assert_eq!(observed.completion_audio_tokens, Some(3));
    assert_eq!(observed.accepted_prediction_tokens, Some(4));
    assert_eq!(observed.rejected_prediction_tokens, Some(5));
    assert_eq!(observed.tool_use_prompt_tokens, Some(6));
    assert_eq!(observed.prompt_audio_seconds, Some(1.5));
}

/// Polled video generation may report `inference_time_s`/`peak_memory_mb`
/// on more than one poll response as the job progresses (both fields are
/// server-reported running totals, not fixed per-poll snapshots: peak
/// memory is monotonically non-decreasing across polls, and inference
/// time accrues as generation continues). `absorb_endpoint_metrics` is
/// intentionally last-finite-wins across the poll sequence, matching the
/// "freshest data wins" reconciliation already used for usage in
/// `absorb_usage`/`find_last_non_empty_usage` — an earlier, less-complete
/// poll value must not shadow a later, more-complete one. This
/// intentionally diverges from the Python first-non-null merge.
#[test]
fn absorb_endpoint_metrics_keeps_last_finite_video_value_across_polls() {
    let mut metrics = ObservedEndpointMetrics::default();

    let intermediate_poll = ResponseData::Video(Box::new(VideoResponseData {
        status: Some("processing".to_owned()),
        inference_time_s: Some(0.4),
        peak_memory_mb: Some(1024.0),
        ..Default::default()
    }));
    absorb_endpoint_metrics(&intermediate_poll, &mut metrics);
    assert_eq!(metrics.video_inference_seconds, Some(0.4));
    assert_eq!(metrics.video_peak_memory_mb, Some(1024.0));

    let terminal_poll = ResponseData::Video(Box::new(VideoResponseData {
        status: Some("completed".to_owned()),
        inference_time_s: Some(1.5),
        peak_memory_mb: Some(2048.0),
        ..Default::default()
    }));
    absorb_endpoint_metrics(&terminal_poll, &mut metrics);

    assert_eq!(metrics.video_inference_seconds, Some(1.5));
    assert_eq!(metrics.video_peak_memory_mb, Some(2048.0));
}

/// A later poll that omits the field (e.g. a mid-sequence status update
/// with no `inference_time_s`/`peak_memory_mb` at all) must not clobber
/// an already-observed finite value.
#[test]
fn absorb_endpoint_metrics_retains_prior_value_when_later_poll_omits_it() {
    let mut metrics = ObservedEndpointMetrics::default();

    let first_poll = ResponseData::Video(Box::new(VideoResponseData {
        status: Some("processing".to_owned()),
        inference_time_s: Some(0.4),
        peak_memory_mb: Some(1024.0),
        ..Default::default()
    }));
    absorb_endpoint_metrics(&first_poll, &mut metrics);

    let later_poll_without_fields = ResponseData::Video(Box::new(VideoResponseData {
        status: Some("processing".to_owned()),
        ..Default::default()
    }));
    absorb_endpoint_metrics(&later_poll_without_fields, &mut metrics);

    assert_eq!(metrics.video_inference_seconds, Some(0.4));
    assert_eq!(metrics.video_peak_memory_mb, Some(1024.0));
}

/// Both fields are assumed-monotonic peak/accruing values, but nothing in
/// `crate::endpoints`' video parsing actually enforces that assumption
/// against the raw poll JSON (see the core crate's OpenAI video-generation endpoint,
/// which decodes `inference_time_s`/`peak_memory_mb` without ordering
/// them). A dialect resetting a counter, a buggy server, or a differing
/// measurement window could report a lower value on a later poll. The
/// merge must be defensively robust to that case and keep the maximum
/// value seen across the whole poll sequence, not whichever value arrived
/// last.
#[test]
fn absorb_endpoint_metrics_keeps_max_video_value_when_later_poll_reports_lower() {
    let mut metrics = ObservedEndpointMetrics::default();

    let higher_poll = ResponseData::Video(Box::new(VideoResponseData {
        status: Some("processing".to_owned()),
        inference_time_s: Some(1.5),
        peak_memory_mb: Some(2048.0),
        ..Default::default()
    }));
    absorb_endpoint_metrics(&higher_poll, &mut metrics);
    assert_eq!(metrics.video_inference_seconds, Some(1.5));
    assert_eq!(metrics.video_peak_memory_mb, Some(2048.0));

    let lower_poll = ResponseData::Video(Box::new(VideoResponseData {
        status: Some("processing".to_owned()),
        inference_time_s: Some(0.4),
        peak_memory_mb: Some(1024.0),
        ..Default::default()
    }));
    absorb_endpoint_metrics(&lower_poll, &mut metrics);

    assert_eq!(metrics.video_inference_seconds, Some(1.5));
    assert_eq!(metrics.video_peak_memory_mb, Some(2048.0));
}

#[test]
fn assistant_message_skips_replay_unsafe_responses_items() {
    // A reasoning-first Responses capture holds
    // [reasoning, message]; the replay filter drops reasoning items, so
    // selecting the first raw message would erase the assistant reply
    // from chained history (and starve `previous_response_id` of its
    // assistant boundary).
    let reasoning = serde_json::json!({"type":"reasoning","summary":[{"type":"summary_text","text":"thinking"}]});
    let message = serde_json::json!({"type":"message","role":"assistant","content":[{"type":"output_text","text":"answer"}]});
    let turn = Turn {
        role: Some("assistant".into()),
        raw_messages: Some(vec![reasoning, message.clone()]),
        ..Turn::default()
    };
    assert_eq!(assistant_message(&turn), Some(message));
}

#[test]
fn assistant_message_keeps_function_call_items() {
    // function_call items are replay-safe and stay eligible as the
    // continuation's assistant turn boundary.
    let call = serde_json::json!({"type":"function_call","name":"lookup","arguments":"{}"});
    let turn = Turn {
        role: Some("assistant".into()),
        raw_messages: Some(vec![call.clone()]),
        ..Turn::default()
    };
    assert_eq!(assistant_message(&turn), Some(call));
}

#[test]
fn assistant_message_from_single_message_turn_is_unchanged() {
    let message = serde_json::json!({"role":"assistant","content":"plain"});
    let turn = Turn {
        role: Some("assistant".into()),
        raw_messages: Some(vec![message.clone()]),
        ..Turn::default()
    };
    assert_eq!(assistant_message(&turn), Some(message));
}
