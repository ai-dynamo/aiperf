// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Owner-local unit controls.

use super::*;

use crate::model::exchange::credit::TurnAccounting;
use crate::model::exchange::credit::TurnDataPolicy;
use crate::model::exchange::endpoint_models::EndpointKey;
use crate::registry::registry_id::RegistryId as EndpointId;

fn assert_send_sync<T: Send + Sync>() {}

fn policy() -> OperationControlPolicy {
    OperationControlPolicy {
        context_overflow_substrings: std::sync::Arc::from(["custom-overflow".to_string()]),
        classify_context_overflow: |message, needles| {
            message.is_some_and(|message| needles.iter().any(|needle| message.contains(needle)))
        },
    }
}

fn report() -> PendingRequestReport {
    PendingRequestReport::new(
        Uuid::nil(),
        ReportDemand {
            ingest: IngestDemand::None,
            raw_exchange: false,
            response_capture: false,
        },
        policy(),
    )
}

#[test]
fn prepared_image_baseline_preserves_original_absence_policy_and_custody() {
    for original in [None, Some(0), Some(1), Some(usize::MAX)] {
        let mut pending = report();
        assert_eq!(pending.prepared_num_images(), None);
        let baseline = original.filter(|count| *count > 0);
        if let Some(images) = baseline {
            pending.set_prepared_num_images(images).unwrap();
            pending.set_prepared_num_images(images).unwrap();
            assert_eq!(
                pending.set_prepared_num_images(images ^ 1),
                Err(RequestReportError::InvalidLifecycle)
            );
        }
        assert_eq!(pending.prepared_num_images(), baseline);
        assert!(!pending.demand.raw_exchange);
        assert!(matches!(pending.counts, RequestTokenCounts::NotRequested));
    }
    let mut pending = report();
    {
        let mut inner = Box::pin(async {
            pending.set_prepared_num_images(2).unwrap();
            std::future::pending::<()>().await;
        });
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(std::future::Future::poll(inner.as_mut(), &mut context).is_pending());
    }
    pending.arm_native_observations().unwrap();
    pending.begin_native_observations().unwrap();
    assert_eq!(
        pending.set_prepared_num_images(2),
        Err(RequestReportError::InvalidLifecycle)
    );
    assert_eq!(pending.prepared_num_images(), Some(2));
}

#[test]
fn original_prepared_input_id_length_preserves_zero_width_and_immutable_custody() {
    for tokens in [0, 1, usize::MAX] {
        let mut pending = report();
        assert_eq!(pending.prepared_input_tokens(), None);
        pending.set_prepared_input_tokens(tokens).unwrap();
        pending.arm_native_observations().unwrap();
        pending.set_prepared_input_tokens(tokens).unwrap();
        assert_eq!(pending.prepared_input_tokens(), Some(tokens));
        assert!(!pending.demand.raw_exchange);
        assert!(matches!(pending.counts, RequestTokenCounts::NotRequested));
        assert_eq!(
            pending.set_prepared_input_tokens(tokens ^ 1),
            Err(RequestReportError::InvalidLifecycle)
        );
        assert_eq!(pending.prepared_input_tokens(), Some(tokens));
    }
    let mut pending = report();
    {
        let mut inner = Box::pin(async {
            pending.set_prepared_input_tokens(0).unwrap();
            std::future::pending::<()>().await;
        });
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(std::future::Future::poll(inner.as_mut(), &mut context).is_pending());
    }
    assert_eq!(pending.prepared_input_tokens(), Some(0));
    pending.arm_native_observations().unwrap();
    pending.begin_native_observations().unwrap();
    assert_eq!(
        pending.set_prepared_input_tokens(0),
        Err(RequestReportError::InvalidLifecycle)
    );
    assert_eq!(pending.prepared_input_tokens(), Some(0));
    let mut settled = report();
    settled
        .freeze_settlement(OperationSettlement {
            terminal: crate::model::exchange::dispatch::ReplayTerminalStatus::Completed,
            at_ns: 17,
        })
        .unwrap();
    assert_eq!(
        settled.set_prepared_input_tokens(0),
        Err(RequestReportError::InvalidLifecycle)
    );
    assert_eq!(settled.prepared_input_tokens(), None);
}

#[test]
fn prepared_choice_attribution_distinguishes_unrecorded_from_original_absence_policy() {
    for choices in [None, Some(0), Some(1), Some(2), Some(u64::MAX)] {
        let mut pending = report();
        assert_eq!(pending.prepared_single_choice(), None);
        let original = choices.is_none_or(|n| n == 1);
        pending.set_prepared_single_choice(original).unwrap();
        pending.set_prepared_single_choice(original).unwrap();
        assert_eq!(pending.prepared_single_choice(), Some(original));
        assert!(!pending.demand.raw_exchange);
        assert!(matches!(pending.counts, RequestTokenCounts::NotRequested));
        assert_eq!(
            pending.set_prepared_single_choice(!original),
            Err(RequestReportError::InvalidLifecycle)
        );
        assert_eq!(pending.prepared_single_choice(), Some(original));
    }
    let mut late = report();
    late.arm_native_observations().unwrap();
    late.begin_native_observations().unwrap();
    assert_eq!(
        late.set_prepared_single_choice(true),
        Err(RequestReportError::InvalidLifecycle)
    );
    assert_eq!(late.prepared_single_choice(), None);
}

#[test]
fn raw_omission_witness_survives_dropped_inner_future_without_absence_inference() {
    let mut pending = report();
    {
        let mut inner = Box::pin(async {
            let (_, mut observation, _, _) = pending.capture_parts();
            observation.mark_raw_omitted().unwrap();
            std::future::pending::<()>().await;
        });
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(std::future::Future::poll(inner.as_mut(), &mut context).is_pending());
    }
    assert!(pending.raw_omitted());
    assert!(matches!(pending.response(), ReportPayload::Unresolved));
    assert!(pending.response_capture_witness.is_none());
    assert!(pending.report_error().is_none());
    pending.completion_started = true;
    assert_eq!(
        pending.capture_parts().1.mark_raw_omitted(),
        Err(RequestReportError::InvalidLifecycle)
    );
    assert!(pending.raw_omitted());
    assert_eq!(
        pending.report_error(),
        Some(&RequestReportError::InvalidLifecycle)
    );
}

#[test]
fn native_observation_provenance_never_resets_a_live_or_staged_trace() {
    let mut unregistered = report();
    assert!(!unregistered.can_stage_native_observations());
    assert_eq!(
        unregistered.stage_native_observations(DeferredNativeObservations::default()),
        Err(RequestReportError::InvalidLifecycle)
    );

    let mut live = report();
    live.arm_native_observations().unwrap();
    live.begin_native_observations().unwrap();
    assert!(!live.can_stage_native_observations());
    assert_eq!(
        live.take_native_observations().unwrap_err(),
        RequestReportError::InvalidLifecycle
    );
    assert_eq!(
        live.arm_native_observations(),
        Err(RequestReportError::InvalidLifecycle)
    );

    let mut emitted = report();
    emitted.arm_native_observations().unwrap();
    emitted.begin_native_observations().unwrap();
    emitted.finish_native_observations().unwrap();
    assert!(emitted.take_native_observations().unwrap().is_none());
    assert!(!emitted.can_stage_native_observations());

    let mut staged = report();
    staged.arm_native_observations().unwrap();
    staged.arm_native_observations().unwrap();
    staged
        .stage_native_observations(DeferredNativeObservations {
            usage: ObservedUsage {
                prompt_tokens: Some(0),
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap();
    assert_eq!(
        staged.stage_native_observations(DeferredNativeObservations::default()),
        Err(RequestReportError::InvalidLifecycle)
    );
    assert_eq!(
        staged
            .take_native_observations()
            .unwrap()
            .unwrap()
            .usage
            .prompt_tokens,
        Some(0)
    );
    assert!(staged.take_native_observations().unwrap().is_none());
}

#[test]
fn deferred_native_observations_charge_capacity_once_and_reject_nonfinite_usage() {
    let mut pending = report();
    let baseline = pending.retained_bytes();
    let tokens = Vec::with_capacity(32);
    let expected = baseline
        + std::mem::size_of::<DeferredNativeObservations>()
        + tokens.capacity() * std::mem::size_of::<NativeTokenObservation>();
    pending.arm_native_observations().unwrap();
    pending
        .stage_native_observations(DeferredNativeObservations {
            tokens,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(pending.retained_bytes(), expected);
    let _ = pending.take_native_observations().unwrap();
    assert_eq!(pending.retained_bytes(), baseline);
    assert!(pending.take_native_observations().unwrap().is_none());

    let mut invalid = report();
    invalid.arm_native_observations().unwrap();
    assert_eq!(
        invalid.stage_native_observations(DeferredNativeObservations {
            usage: ObservedUsage {
                prompt_audio_seconds: Some(f64::NAN),
                ..Default::default()
            },
            ..Default::default()
        }),
        Err(RequestReportError::InvalidLifecycle)
    );
}

#[test]
fn deferred_native_observation_debug_omits_provider_text() {
    let observations = DeferredNativeObservations {
        load_report: Some(ObservedLoadReport {
            raw: "provider-secret-canary".into(),
            cpu_utilization: Some(0.0),
            mem_utilization: None,
            application_utilization: None,
            rps_fractional: None,
            eps: None,
            named_metrics: Default::default(),
            utilization: Default::default(),
        }),
        spec_decode_acceptance: Some(ObservedSpecDecodeAcceptance {
            engine: "provider-secret-canary".into(),
            mean_acceptance_length: 0.0,
            draft_acceptance_rate: 0.0,
            acceptance_histogram: Default::default(),
            num_accepted_draft_tokens: 0,
            num_draft_tokens: 0,
            num_spec_steps: 0,
            num_spec_tokens: None,
            completion_tokens: None,
            per_step_accepted: None,
            per_step_drafted: None,
        }),
        ..Default::default()
    };
    assert!(!format!("{observations:?}").contains("provider-secret-canary"));
    assert!(observations.has_finite_values());
}

#[test]
fn accepted_failure_preserves_original_error_type_without_a_record_sidecar() {
    let delivered = MeasuredOutcome {
        uuid: Uuid::nil(),
        settlement: OperationSettlement {
            terminal: crate::model::exchange::dispatch::ReplayTerminalStatus::Failed,
            at_ns: 17,
        },
        observations: None,
        control: OperationControlFacts {
            context_overflow: false,
        },
        result: Err(anyhow::Error::new(std::io::Error::from(
            std::io::ErrorKind::InvalidInput,
        ))),
    };
    assert_eq!(
        delivered
            .result
            .unwrap_err()
            .downcast_ref::<std::io::Error>()
            .unwrap()
            .kind(),
        std::io::ErrorKind::InvalidInput
    );
}

#[test]
fn freezes_require_explicit_original_authority_and_reject_conflicts() {
    let mut pending = report();
    assert!(pending.control.is_none());
    pending
        .freeze_control(Some(&crate::model::exchange::measure::ErrorDetails::http(
            400,
            "custom-overflow",
        )))
        .unwrap();
    assert!(pending.control.unwrap().context_overflow);
    assert_eq!(
        pending.freeze_control(None),
        Err(RequestReportError::InvalidLifecycle)
    );
    let settlement = OperationSettlement {
        terminal: crate::model::exchange::dispatch::ReplayTerminalStatus::Failed,
        at_ns: 17,
    };
    pending.freeze_settlement(settlement).unwrap();
    pending.freeze_settlement(settlement).unwrap();
    assert_eq!(
        pending.freeze_settlement(OperationSettlement {
            at_ns: 18,
            ..settlement
        }),
        Err(RequestReportError::InvalidLifecycle)
    );
    assert!(!format!("{:?}", policy()).contains("custom-overflow"));
}

#[test]
fn report_payloads_remain_owned_and_send() {
    fn assert_send<T: Send + 'static>() {}
    assert_send::<PendingRequestReport>();
    assert_send::<ReadyRequestReport>();
    assert_send::<RequestReportDelivery>();
    assert_send::<MeasuredOutcome>();
}

/// `Dispatchable` is `Send + Sync` and `Request` implements it, so anything
/// reachable from a `Request` field must be too. A body form carrying
/// interior mutability (a `OnceCell` materialization cache, say) breaks this
/// as a compile error rather than a lint, which is what this pins.
#[test]
fn request_stays_send_and_sync() {
    assert_send_sync::<Request>();
    assert_send_sync::<RequestBody>();
}

/// A session backend whose walking operations all refuse; `from_turn` reads
/// only identity fields, never the backend.
#[derive(Debug)]
struct NoWalkBackend;

impl crate::dispatch::turn::RuntimeSessionBackend for NoWalkBackend {
    fn reformat_current_turn(
        &self,
        _turn: &mut TurnToSend,
        _options: crate::dispatch::turn::TurnBuildOptions,
    ) -> Result<()> {
        anyhow::bail!("no walk")
    }

    fn available_turns(&self) -> usize {
        1
    }

    fn build_first_turn(
        &self,
        _owner: &crate::dispatch::turn::SampledSession,
        _max_turns: Option<usize>,
        _options: crate::dispatch::turn::TurnBuildOptions,
    ) -> Result<TurnToSend> {
        anyhow::bail!("no walk")
    }

    fn build_turn_at(
        &self,
        _owner: &crate::dispatch::turn::SampledSession,
        _start_index: usize,
        _max_turns: Option<usize>,
        _options: crate::dispatch::turn::TurnBuildOptions,
    ) -> Result<TurnToSend> {
        anyhow::bail!("no walk")
    }

    fn next_metadata(&self, _turn_index: usize) -> Result<crate::dispatch::turn::TurnMetadata> {
        anyhow::bail!("no walk")
    }

    fn build_next_turn(
        &self,
        _owner: &crate::dispatch::turn::SampledSession,
        _current: &TurnToSend,
        _response: crate::dispatch::turn::PreparedTurnResponse,
        _options: crate::dispatch::turn::TurnBuildOptions,
    ) -> Result<TurnToSend> {
        anyhow::bail!("no walk")
    }

    fn build_next_turn_at(
        &self,
        _owner: &crate::dispatch::turn::SampledSession,
        _index: usize,
        _num_turns: usize,
        _response: crate::dispatch::turn::PreparedTurnResponse,
        _options: crate::dispatch::turn::TurnBuildOptions,
    ) -> Result<TurnToSend> {
        anyhow::bail!("no walk")
    }
}

/// `PreparedTurn::from_turn` carries the turn's `response_capture` onto the
/// built `Request` — the producer hop. The HTTP sink reads this `Request`
/// directly; the `project.rs` projection carries the field onward for the
/// plugin boundary's consumers. Distinct policies must preserve the actual
/// topology rather than forcing a text-only consumer's turn to be final.
#[test]
fn from_turn_carries_response_capture() {
    let mut turn = TurnToSend {
        cache_bust: None,
        is_spawn: false,
        credit_phase: crate::model::exchange::credit::CreditPhase::Profiling,
        uuid: Uuid::from_u128(7),
        effective_model: None,
        conversation_id: "conversation".to_string(),
        x_correlation_id: "session".to_string(),
        request_correlation_id: "session".to_string(),
        turn_index: 0,
        num_turns: 1,
        input_length: 4,
        input_tokens: Some(4),
        max_output_tokens: 2,
        max_output_tokens_authored: true,
        messages: Vec::new(),
        request_body: None,
        request_headers: crate::model::exchange::headers::HeaderList::new(),
        request_parameters: crate::model::exchange::query::QueryParams::new(),
        endpoint_path: None,
        endpoint: crate::model::exchange::credit::TurnEndpoint::Prepared(
            crate::model::exchange::credit::PreparedEndpointReference {
                key: EndpointKey::from_index(0),
                endpoint_id: EndpointId::new("chat").unwrap(),
            },
        ),
        streaming: false,
        audio_duration_seconds: None,
        image_count: None,
        num_choices: None,
        timestamp_ms: None,
        delay_ms: None,
        trace_hash_ids: None,
        raw_token_ids: None,
        data_policy: TurnDataPolicy::ordinary(),
        response_capture: crate::model::exchange::transport::ResponseCapture::Auto,
        cancel_after_ns: None,
        url_index: None,
        deferred_body: false,
        session: crate::dispatch::turn::SampledSession {
            conversation_id: "conversation".to_string(),
            x_correlation_id: "session".to_string(),
            backend: std::rc::Rc::new(NoWalkBackend),
        },
        generate: None,
        source_kind: None,
        replay_source: None,
        agent_depth: 0,
        parent_correlation_id: None,
        root_correlation_id: None,
        accounting: TurnAccounting::Session,
        cache_bust_marker: None,
        cache_bust_target: None,
        outside_slice: false,
        slice_lane: None,
        output_token_limit_override: None,
        current_turn_boundary: None,
    };
    use crate::model::exchange::transport::ResponseCapture;
    for capture in [
        ResponseCapture::Auto,
        ResponseCapture::TextOnly,
        ResponseCapture::chat_message(
            std::num::NonZeroU32::new(1024).unwrap(),
            std::num::NonZeroU32::new(2048).unwrap(),
            None,
        ),
    ] {
        for num_turns in [1, 2] {
            let mut source = turn.clone();
            source.response_capture = capture;
            source.num_turns = num_turns;
            let prepared = PreparedTurn::from_turn(source, "test-model");
            assert_eq!(prepared.request.response_capture, capture);
            assert_eq!(prepared.request.is_final_turn, num_turns == 1);
            assert!(prepared.deferred.is_none());
            assert!(!prepared.is_spawn);
            assert!(prepared.parent_correlation_id.is_none());
        }
    }

    // Only a one-token override marks a priming request on the wire request,
    // and the slice facts chain onto the issued credit.
    assert!(
        !PreparedTurn::from_turn(turn.clone(), "test-model")
            .request
            .asks_for_one_token
    );
    for (limit, primer) in [(1, true), (2, false)] {
        let mut primed = turn.clone();
        primed.output_token_limit_override = std::num::NonZeroU32::new(limit);
        primed.outside_slice = true;
        primed.slice_lane = Some(3);
        let credit = primed.to_issued_credit(1, 0, None);
        assert_eq!(
            (
                credit.outside_slice,
                credit.slice_lane,
                credit.asks_for_one_token
            ),
            (true, Some(3), primer)
        );
        let prepared = PreparedTurn::from_turn(primed, "test-model");
        assert_eq!(prepared.request.asks_for_one_token, primer);
    }

    // Prepared wire facts survive both known and opaque request projection.
    for choices in [None, Some(1), Some(3)] {
        let mut source = turn.clone();
        source.num_choices = choices;
        let prepared = PreparedTurn::from_turn(source, "test-model");
        assert_eq!(prepared.request.num_choices, choices);
    }

    let mut child = turn.clone();
    child.x_correlation_id = "child-session".to_owned();
    child.request_correlation_id = "wire-child".to_owned();
    child.parent_correlation_id = Some("direct-parent".to_owned());
    child.root_correlation_id = Some("lineage-root".to_owned());
    child.is_spawn = true;
    let prepared = PreparedTurn::from_turn(child, "test-model");
    assert!(prepared.is_spawn);
    assert_eq!(
        prepared.parent_correlation_id.as_deref(),
        Some("direct-parent")
    );
    assert_eq!(prepared.runtime_session_id, "child-session");
    assert_eq!(
        prepared.request.x_correlation_id.as_deref(),
        Some("wire-child")
    );

    let marker = crate::model::exchange::cache_bust::CacheBustMarker {
        target: crate::model::exchange::cache_bust::CacheBustTarget::SystemPrefix,
        text: "[rid:3af359325ea9]\n\n".into(),
    };
    turn.cache_bust = Some(marker.clone());
    turn.deferred_body = true;
    let credit = turn.to_issued_credit(0, 0, None);
    assert_eq!(credit.cache_bust, Some(marker.clone()));
    assert_eq!(credit.to_identity().cache_bust, Some(marker.clone()));
    let prepared = PreparedTurn::from_turn(turn, "test-model");
    assert_eq!(prepared.deferred.unwrap().cache_bust, Some(marker));
}
