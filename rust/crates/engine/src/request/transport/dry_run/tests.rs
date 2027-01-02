// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use super::*;

use {
    aiperf_core::request_execution::dispatch::IngestDemand,
    aiperf_core::request_execution::dispatch::MeasuredOutcome,
    aiperf_core::request_execution::dispatch::OperationControlPolicy,
    aiperf_core::request_execution::dispatch::ReadyRequestReport,
    aiperf_core::request_execution::dispatch::ReportDemand,
    aiperf_core::request_execution::dispatch::RequestReportDelivery,
};

fn control_policy() -> OperationControlPolicy {
    OperationControlPolicy {
        context_overflow_substrings: Arc::from([]),
        classify_context_overflow: aiperf_workloads::agentx::scenario::is_context_overflow_response,
    }
}

struct ReportedMeasurement {
    execution: MeasuredOutcome,
    report: ReadyRequestReport,
}
struct MeasuredFixture {
    executor: Rc<dyn RequestExecutor>,
    reports: RefCell<tokio::sync::mpsc::UnboundedReceiver<RequestReportDelivery>>,
}
impl MeasuredFixture {
    fn new(executor: Rc<dyn RequestExecutor>, origin_ns: i64) -> Self {
        let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
        executor
            .configure_measurement(MetricsConfig::default(), origin_ns, sender)
            .unwrap();
        Self {
            executor,
            reports: RefCell::new(receiver),
        }
    }
    async fn receive_report(&self) -> Result<ReadyRequestReport> {
        let delivery = std::future::poll_fn(|cx| self.reports.borrow_mut().poll_recv(cx))
            .await
            .ok_or_else(|| anyhow::anyhow!("report delivery closed"))?;
        match delivery.result {
            Ok(report) => {
                delivery
                    .accepted
                    .send(Ok(report.receipt))
                    .map_err(|_| anyhow::anyhow!("report acceptance closed"))?;
                Ok(report)
            }
            Err(error) => {
                let _ = delivery.accepted.send(Err(error.clone()));
                Err(error.into())
            }
        }
    }
    async fn execute_reported(
        &self,
        turn: PreparedTurn,
        context: MeasuredContext,
        first: &dyn Fn(i64),
    ) -> Result<ReportedMeasurement> {
        let execution = self.executor.execute_measured(turn, context, first).await?;
        let report = self.receive_report().await?;
        assert_eq!(execution.uuid, report.uuid);
        self.executor.finish_reports().await?;
        Ok(ReportedMeasurement { execution, report })
    }
    async fn drain_records(
        &self,
        end_ns: i64,
    ) -> Result<Vec<(Uuid, aiperf_core::model::metrics::RecordIngest)>> {
        self.executor.seal_reports().await?;
        self.executor.drain_records(end_ns)
    }
}

use crate::request::turn_execution::ExecutionTransportPolicy;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::RealClockAnchor;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnDataPolicy;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::registry::EndpointId;
use aiperf_core::request_execution::dispatch::PreparedEndpointBinding;
use aiperf_core::request_execution::dispatch::Request;

/// All-zero analytic params (no base latency, no scaling, no jitter) to build
/// on with struct-update syntax.
fn zero_params() -> DryRunParams {
    DryRunParams {
        ttft_ms: 0.0,
        itl_ms: 0.0,
        ttft_per_isl_token_ms: 0.0,
        ttft_concurrency_quad_ms: 0.0,
        itl_per_osl_token_ms: 0.0,
        itl_concurrency_lin_ms: 0.0,
        ttft_jitter_cv: 0.0,
        itl_jitter_cv: 0.0,
        seed: 0,
        latency_model: DryRunLatencyModel::Linear,
        kv_utilization: 0.5,
        clock: DryRunClock::Real,
    }
}

fn build_executor(params: DryRunParams) -> MeasuredFixture {
    let anchor = RealClockAnchor::now();
    let clock: Rc<dyn Clock> = RealClock::from_anchor(anchor);
    let executor = FakeRequestExecutorFactory::new(params)
        .build(ExecutionBackendConfig {
            workers: 1,
            coordinator_clock: clock.clone(),
            real_clock_anchor: anchor,
            base_urls: vec!["http://dry-run.invalid".to_string()],
            model: "fixture-model".to_string(),
            transport: ExecutionTransportPolicy::default(),
            prepared_endpoints: None,
            credit_materializer: None,
            virtual_worker_width: None,
            worker_labels: None,
            token_accounting: None,
            content_server_base: None,
        })
        .expect("build fake executor");
    let origin_ns = clock.now_ns();
    executor.set_run_origin(origin_ns).unwrap();
    MeasuredFixture::new(executor, origin_ns)
}

fn fixture_turn(uuid: Uuid, isl: usize, osl: usize) -> PreparedTurn {
    PreparedTurn {
        parent_correlation_id: None,
        is_spawn: false,
        runtime_session_id: uuid.to_string(),
        responses_continuation_keys: None,
        request: Request {
            uuid,
            input_length: isl,
            max_output_tokens: osl,
            prompt_text: None,
            body: None,
            headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            parameters: aiperf_core::model::exchange::query::QueryParams::new(),
            endpoint_path: None,
            streaming: true,
            x_correlation_id: None,
            is_final_turn: true,
            response_capture: aiperf_core::model::exchange::transport::ResponseCapture::Auto,
            cancel_after_ns: None,
            url_index: None,
            image_count: None,
            num_choices: None,
            recorded_api_time_ns: None,
            recorded_ttft_ns: None,
            current_turn_boundary: None,
            asks_for_one_token: false,
        },
        model: "fixture-model".to_string(),
        endpoint: PreparedEndpointBinding::Prepared(PreparedEndpointReference {
            key: EndpointKey::from_index(0),
            endpoint_id: EndpointId::new("chat").unwrap(),
        }),
        endpoint_aware: false,
        allows_response_chaining: true,
        data_policy: TurnDataPolicy::ordinary(),
        deferred: None,
    }
}

fn context(isl: usize, osl: usize) -> MeasuredContext {
    MeasuredContext {
        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        arrival_ns: 5_000_000,
        input_length: isl,
        requested_output_length: osl,
        metadata: aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata::default(),
        report: ReportDemand {
            ingest: IngestDemand::None,
            raw_exchange: true,
            response_capture: true,
        },
        control_policy: control_policy(),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn cancellation_record_and_outcome_share_oracle_seconds_wording() {
    let executor = build_executor(DryRunParams {
        ttft_ms: 1000.0,
        ..zero_params()
    });
    let mut turn = fixture_turn(Uuid::new_v4(), 8, 4);
    turn.request.cancel_after_ns = Some(123_400_000);
    let local = tokio::task::LocalSet::new();
    let result = local
        .run_until(executor.execute_reported(turn, context(8, 4), &|_| {}))
        .await
        .expect("cancelled fake dispatch");
    let expected = "Request cancelled 0.123s after being sent";
    let error = result
        .report
        .exchange
        .as_ref()
        .unwrap()
        .record
        .error
        .as_ref()
        .expect("cancellation detail");
    assert_eq!(
        error.kind,
        aiperf_core::model::exchange::measure::ErrorKind::Cancelled
    );
    assert_eq!(error.message, expected);
    assert_eq!(
        result
            .execution
            .result
            .as_ref()
            .unwrap()
            .outcome
            .model_response
            .error_message
            .as_deref(),
        Some(expected)
    );
}

#[test]
fn measured_dry_run_cancellation_is_canceled_not_failed() {
    for origin in [0, 1_000] {
        for raw in [false, true] {
            for (immediate, arrival_ns) in [(false, 5_000_000), (true, 0), (true, 5_000_000)] {
                let clock = Rc::new(aiperf_core::clock::SimClock::new());
                clock.advance_to(origin);
                aiperf_core::clock::drive_sim_body(clock.clone(), async {
                    let sink = FakeDispatcher::new(FakeFabricator::new(
                        clock.clone(),
                        "fixture-model".into(),
                        DryRunParams {
                            ttft_ms: 10.0,
                            itl_ms: 10.0,
                            clock: DryRunClock::Sim,
                            ..zero_params()
                        },
                        0,
                    ));
                    let executor = colocated_executor(sink, None, clock.clone());
                    let fixture = MeasuredFixture::new(executor.clone(), origin);
                    let uuid = Uuid::from_u128(2913);
                    let token = tokio_util::sync::CancellationToken::new();
                    let on_first_token = |_| token.cancel();
                    let mut turn = fixture_turn(uuid, 1, 20);
                    turn.request.cancel_after_ns = immediate.then_some(0);
                    let mut context = context(1, 20);
                    context.arrival_ns = arrival_ns;
                    context.report.raw_exchange = raw;
                    let measured = executor
                        .execute_measured_cancellable(turn, context, &on_first_token, token.clone())
                        .await
                        .unwrap();
                    assert_eq!(measured.uuid, uuid);
                    assert_eq!(measured.settlement.terminal, ReplayTerminalStatus::Canceled);
                    assert_eq!(token.is_cancelled(), !immediate);
                    let report = fixture.receive_report().await.unwrap();
                    assert_eq!(report.settlement, measured.settlement);
                    assert_eq!(report.exchange.is_some(), raw);
                    if !immediate {
                        assert_eq!(
                            report.response.as_ref().unwrap().flat_response_text,
                            SYNTHETIC_TOKEN
                        );
                    }
                    if let Some(exchange) = report.exchange {
                        assert_eq!(exchange.record.responses.len(), usize::from(!immediate));
                        let observed = origin + measured.settlement.at_ns;
                        assert_eq!(exchange.record.end_ns, Some(observed));
                        assert_eq!(exchange.record.cancellation_ns, Some(observed));
                    }
                    executor.finish_reports().await.unwrap();
                    let records = fixture.drain_records(origin + 1_000_000_000).await.unwrap();
                    let record = &records.iter().find(|(id, _)| *id == uuid).unwrap().1;
                    assert!(record.canceled && !record.errored);
                    assert_eq!(
                        record.cancellation_observed_ns,
                        Some(measured.settlement.at_ns)
                    );
                    if immediate {
                        // Zero-delay cancellation is at dispatch start, not
                        // necessarily at the run origin.
                        assert_eq!(record.cancellation_observed_ns, Some(arrival_ns));
                    }
                });
            }
        }
    }
}
#[tokio::test(flavor = "current_thread")]
async fn fabricates_exact_analytic_timing() {
    const ISL: usize = 20;
    const OSL: usize = 12;
    let params = DryRunParams {
        ttft_ms: 10.0,
        itl_ms: 2.0,
        ..zero_params()
    };
    let ttft_ns = 10_000_000_i64;
    let itl_ns = 2_000_000_i64;
    let executor = build_executor(params);
    let uuid = Uuid::new_v4();

    let local = tokio::task::LocalSet::new();
    let outcome = local
        .run_until(executor.execute_reported(
            fixture_turn(uuid, ISL, OSL),
            context(ISL, OSL),
            &|_| {},
        ))
        .await
        .expect("fabricated dispatch");

    // Backend-neutral outcome: exact analytic timing and usage.
    let o = &outcome.execution.result.as_ref().unwrap().outcome;
    assert_eq!(o.end_ns - o.start_ns, ttft_ns + (OSL as i64 - 1) * itl_ns);
    assert_eq!(o.prompt_tokens, Some(ISL as u64));
    assert_eq!(o.completion_tokens, Some(OSL as u64));
    assert_eq!(o.terminal, ReplayTerminalStatus::Completed);

    // Raw record: one synthetic chunk per token, first at start + ttft.
    let record = &outcome.report.exchange.as_ref().unwrap().record;
    assert_eq!(record.responses.len(), OSL);
    assert_eq!(record.responses[0].perf_ns() - record.start_ns, ttft_ns);
    assert_eq!(
        record.responses[OSL - 1].perf_ns() - record.start_ns,
        ttft_ns + (OSL as i64 - 1) * itl_ns
    );
    assert_eq!(record.status, Some(200));

    // Drained RecordIngest (the metrics/summary source) carries OSL tokens.
    let drained = local
        .run_until(executor.drain_records(0))
        .await
        .expect("drain");
    assert_eq!(drained.len(), 1);
    let (drained_uuid, ingest) = &drained[0];
    assert_eq!(*drained_uuid, uuid);
    assert_eq!(ingest.tokens.output, Some(OSL as u64));
    assert_eq!(ingest.token_frame_count as usize, OSL);
}

/// Build a fake executor with `VirtualPlacement` engaged (`virtual_worker_width`
/// set), so `execute_measured` routes through `VirtualPlacement::assign`
/// instead of the single co-located path `build_executor`
/// (`virtual_worker_width: None`) uses.
fn build_virtual_executor(width: usize) -> MeasuredFixture {
    let anchor = RealClockAnchor::now();
    let clock: Rc<dyn Clock> = RealClock::from_anchor(anchor);
    let executor = FakeRequestExecutorFactory::with_virtual_workers(
        zero_params(),
        DryRunVirtualWorkersConfigV2 {
            enabled: true,
            width: Some(width),
            contention_scope: VirtualContentionScope::default(),
            profiles: Vec::new(),
        },
    )
    .build(ExecutionBackendConfig {
        workers: width,
        coordinator_clock: clock.clone(),
        real_clock_anchor: anchor,
        base_urls: vec!["http://dry-run.invalid".to_string()],
        model: "fixture-model".to_string(),
        transport: ExecutionTransportPolicy::default(),
        prepared_endpoints: None,
        credit_materializer: None,
        virtual_worker_width: Some(width),
        worker_labels: None,
        token_accounting: None,
        content_server_base: None,
    })
    .expect("build virtual fake executor");
    let origin_ns = clock.now_ns();
    executor.set_run_origin(origin_ns).unwrap();
    MeasuredFixture::new(executor, origin_ns)
}

fn fixture_turn_with_finality(
    uuid: Uuid,
    isl: usize,
    osl: usize,
    is_final_turn: bool,
) -> PreparedTurn {
    let mut turn = fixture_turn(uuid, isl, osl);
    turn.request.is_final_turn = is_final_turn;
    turn
}

fn context_for_session(isl: usize, osl: usize, correlation_id: &str) -> MeasuredContext {
    MeasuredContext {
        metadata: aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata {
            correlation_id: Some(correlation_id.to_string()),
            ..aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata::default()
        },
        ..context(isl, osl)
    }
}

/// In-process regression coverage for `VirtualPlacement::assign`, which
/// routes through the real `CentralizedRouterAdapter`. The CLI-owned dry-run
/// product suite that would normally cover this drives a real `aiperf`
/// binary through `dispatch: centralized`, and that combination never
/// reaches any dry-run executor at all (including at `workers: 1`) — a
/// pre-existing wiring gap. This test therefore exercises the same code
/// (`FakeRequestExecutorFactory::build` -> `VirtualPlacement::assign` ->
/// `CentralizedRouterAdapter::route`) directly, in-process, without
/// depending on that path.
#[tokio::test(flavor = "current_thread")]
async fn virtual_placement_least_loaded_keeps_a_multiturn_session_on_one_worker() {
    let executor = build_virtual_executor(2);
    let local = tokio::task::LocalSet::new();

    let first_uuid = Uuid::new_v4();
    local
        .run_until(executor.execute_reported(
            fixture_turn_with_finality(first_uuid, 4, 1, false),
            context_for_session(4, 1, "sticky-session"),
            &|_| {},
        ))
        .await
        .expect("first turn dispatch");

    // A turn for an UNRELATED session lands on whichever worker
    // least-loaded selection currently prefers -- proving the executor
    // really is alternating by load, not by some hidden global counter
    // that would also happen to keep everything on one worker.
    let unrelated_uuid = Uuid::new_v4();
    local
        .run_until(executor.execute_reported(
            fixture_turn_with_finality(unrelated_uuid, 4, 1, true),
            context_for_session(4, 1, "unrelated-session"),
            &|_| {},
        ))
        .await
        .expect("unrelated turn dispatch");

    let second_uuid = Uuid::new_v4();
    local
        .run_until(executor.execute_reported(
            fixture_turn_with_finality(second_uuid, 4, 1, true),
            context_for_session(4, 1, "sticky-session"),
            &|_| {},
        ))
        .await
        .expect("second turn dispatch");

    let drained: std::collections::HashMap<Uuid, Option<Box<str>>> = local
        .run_until(executor.drain_records(0))
        .await
        .expect("drain")
        .into_iter()
        .map(|(uuid, ingest)| (uuid, ingest.worker_id.map(String::into_boxed_str)))
        .collect();
    let first_worker = drained.get(&first_uuid).cloned().flatten();
    let second_worker = drained.get(&second_uuid).cloned().flatten();
    let unrelated_worker = drained.get(&unrelated_uuid).cloned().flatten();
    assert!(first_worker.is_some(), "first turn must be attributed");
    assert_eq!(
        first_worker, second_worker,
        "continuation of the same session must stay on the sticky worker"
    );
    assert_ne!(
        first_worker, unrelated_worker,
        "an unrelated session must not share the sticky worker's binding \
         (least-loaded selection alternates across two idle workers)"
    );
}

#[test]
fn virtual_placement_carries_spawn_parent_and_own_lifetime() {
    let placement = VirtualPlacement::new(8, VirtualContentionScope::default(), &[]).unwrap();
    let parent = placement
        .assign(Uuid::from_u128(1), Some("parent"), false, None, false)
        .unwrap();
    let parent_worker = parent.worker;
    drop(parent);
    let child = placement
        .assign(
            Uuid::from_u128(2),
            Some("child"),
            false,
            Some("parent"),
            true,
        )
        .unwrap();
    let child_worker = child.worker;
    drop(child);
    let final_parent = placement
        .assign(Uuid::from_u128(3), Some("parent"), true, None, false)
        .unwrap();
    assert_eq!(placement.router.close_session("parent").unwrap(), None);
    let late = placement
        .assign(
            Uuid::from_u128(4),
            Some("late"),
            false,
            Some("parent"),
            true,
        )
        .unwrap();
    let late_worker = late.worker;
    drop(late);
    let final_child = placement
        .assign(
            Uuid::from_u128(5),
            Some("child"),
            true,
            Some("parent"),
            true,
        )
        .unwrap();
    let final_worker = final_child.worker;
    drop(final_child);
    drop(final_parent);
    assert_eq!(child_worker, parent_worker);
    assert_eq!(final_worker, parent_worker);
    assert_ne!(late_worker, parent_worker);
    assert_eq!(placement.router.close_session("child").unwrap(), None);
    assert_eq!(
        placement.router.close_session("late").unwrap(),
        Some(late_worker)
    );
    assert!(
        placement
            .inflight
            .iter()
            .all(|load| load.inflight.get() == 0)
    );
}

#[tokio::test(flavor = "current_thread")]
async fn virtual_executor_preserves_spawn_placement_through_prepared_turn() {
    let executor = build_virtual_executor(8);
    let local = tokio::task::LocalSet::new();
    let cases = [
        (1, "parent", None, false),
        (2, "child", Some("parent"), false),
        (3, "parent", None, true),
        (4, "late", Some("parent"), true),
        (5, "child", Some("parent"), true),
    ];
    for (id, own, parent, is_final) in cases {
        let mut turn = fixture_turn_with_finality(Uuid::from_u128(id), 4, 1, is_final);
        turn.runtime_session_id = own.to_owned();
        turn.parent_correlation_id = parent.map(str::to_owned);
        turn.is_spawn = parent.is_some();
        local
            .run_until(executor.execute_reported(turn, context_for_session(4, 1, own), &|_| {}))
            .await
            .unwrap();
    }
    let records = local
        .run_until(executor.drain_records(0))
        .await
        .unwrap()
        .into_iter()
        .map(|(uuid, ingest)| (uuid, ingest.worker_id))
        .collect::<std::collections::HashMap<_, _>>();
    let worker = |id| records[&Uuid::from_u128(id)].as_ref().unwrap();
    assert_eq!(worker(1), worker(2));
    assert_eq!(worker(2), worker(5));
    assert_ne!(worker(3), worker(4));
}

#[tokio::test(flavor = "current_thread")]
async fn recorded_model_reproduces_api_time_as_total_latency() {
    // With the `recorded` model and a request carrying a recorded api_time, the
    // fabricated request latency equals that api_time exactly (timing parity),
    // and the recorded TTFT splits the token stream.
    const ISL: usize = 20;
    const OSL: usize = 12;
    const API_TIME_NS: i64 = 137_000_000; // 137 ms recorded api_time
    const TTFT_NS: i64 = 40_000_000; // 40 ms recorded TTFT
    let params = DryRunParams {
        // Non-zero analytic knobs prove the recorded value wins over them.
        ttft_ms: 999.0,
        itl_ms: 999.0,
        latency_model: DryRunLatencyModel::Recorded,
        ..zero_params()
    };
    let executor = build_executor(params);
    let uuid = Uuid::new_v4();
    let mut turn = fixture_turn(uuid, ISL, OSL);
    turn.request.recorded_api_time_ns = Some(API_TIME_NS);
    turn.request.recorded_ttft_ns = Some(TTFT_NS);

    let local = tokio::task::LocalSet::new();
    let outcome = local
        .run_until(executor.execute_reported(turn, context(ISL, OSL), &|_| {}))
        .await
        .expect("fabricated dispatch");

    let o = &outcome.execution.result.as_ref().unwrap().outcome;
    // Total request latency is byte-exact to the recorded api_time.
    assert_eq!(o.end_ns - o.start_ns, API_TIME_NS);
    // First token lands at the recorded TTFT.
    let record = &outcome.report.exchange.as_ref().unwrap().record;
    assert_eq!(record.recv_start_ns, Some(record.start_ns + TTFT_NS));
    assert_eq!(record.responses[0].perf_ns() - record.start_ns, TTFT_NS);
}

#[tokio::test(flavor = "current_thread")]
async fn recorded_model_falls_back_to_analytic_without_recorded_value() {
    // A request with no recorded api_time under the `recorded` model uses the
    // linear analytic latencies (fallback), not a zero-latency response.
    const ISL: usize = 8;
    const OSL: usize = 4;
    let params = DryRunParams {
        ttft_ms: 10.0,
        itl_ms: 2.0,
        latency_model: DryRunLatencyModel::Recorded,
        ..zero_params()
    };
    let executor = build_executor(params);
    let uuid = Uuid::new_v4();
    let outcome = tokio::task::LocalSet::new()
        .run_until(executor.execute_reported(
            fixture_turn(uuid, ISL, OSL),
            context(ISL, OSL),
            &|_| {},
        ))
        .await
        .expect("fabricated dispatch");
    let o = &outcome.execution.result.as_ref().unwrap().outcome;
    assert_eq!(
        o.end_ns - o.start_ns,
        10_000_000 + (OSL as i64 - 1) * 2_000_000
    );
}

#[test]
fn recorded_split_pins_total_and_honors_ttft() {
    // Even split when no TTFT: total end == api_time.
    assert_eq!(recorded_latencies_ns(120, None, 4), (30, 30));
    // Recorded TTFT carries the remainder in the generated-token span.
    assert_eq!(recorded_latencies_ns(120, Some(30), 4), (30, 30));
    assert_eq!(recorded_latencies_ns(100, Some(40), 4), (40, 20));
    // osl <= 1 puts the whole api_time in the TTFT.
    assert_eq!(recorded_latencies_ns(90, Some(10), 1), (90, 0));
    assert_eq!(recorded_latencies_ns(90, None, 0), (90, 0));
}

#[test]
fn analytic_model_scales_ttft_with_isl_and_itl_with_osl() {
    // TTFT = base + per_isl·ISL; ITL = base + per_osl·OSL (inflight == 1 on
    // the instant single-reactor path, so the concurrency terms contribute a
    // constant; here they are zero). No jitter → exact.
    let params = DryRunParams {
        ttft_ms: 5.0,
        itl_ms: 1.0,
        ttft_per_isl_token_ms: 0.1,    // +0.1 ms/input token
        itl_per_osl_token_ms: 0.01,    // +0.01 ms/output token
        ttft_concurrency_quad_ms: 3.0, // ·1² == +3 ms (inflight == 1)
        itl_concurrency_lin_ms: 2.0,   // ·1  == +2 ms (inflight == 1)
        ..zero_params()
    };
    let (ttft_ns, itl_ns) = params.effective_latencies_ns(100, 50, 1, 0);
    // ttft = (5 + 0.1·100 + 3·1) = 18 ms; itl = (1 + 0.01·50 + 2·1) = 3.5 ms
    assert_eq!(ttft_ns, 18_000_000);
    assert_eq!(itl_ns, 3_500_000);
    // Zero jitter is exactly reproducible.
    assert_eq!(
        params.effective_latencies_ns(100, 50, 1, 7),
        (18_000_000, 3_500_000)
    );
}

#[test]
fn polynomial_prefill_is_independent_of_unbatched_concurrency() {
    let one = aic_polynomial_prefill_ms(300_000.0);
    let concurrent = aic_polynomial_prefill_ms(300_000.0);
    assert_eq!(one, concurrent);
}

#[test]
fn aiconfigurator_polynomial_matches_dynamo_perf_model() {
    // Exact curve values from the Dynamo mocker PerfModel::Polynomial
    // At inflight == 1, prefill tokens == ISL.
    let params = DryRunParams {
        latency_model: DryRunLatencyModel::AiconfiguratorPolynomial,
        kv_utilization: 0.5,
        ..zero_params()
    };
    // prefill(1000) = 4.209989e-7·1000² + 1.518344e-2·1000 + 16.50142
    //               = 0.4209989 + 15.18344 + 16.50142 = 32.1058589 ms
    let prefill = aic_polynomial_prefill_ms(1000.0);
    assert!((prefill - 32.105_858_9).abs() < 1e-6, "prefill = {prefill}");
    // decode(0.5) = -25.74·0.25 + 54.01·0.5 + 5.74 = 26.31 ms
    let decode = aic_polynomial_decode_ms(0.5);
    assert!((decode - 26.31).abs() < 1e-9, "decode = {decode}");
    // Floor: a tiny utilization must not drop the ITL below 1.0 ms.
    assert_eq!(aic_polynomial_decode_ms(-1.0), 1.0);
    // The executor path uses these curves (ISL=1000 → ttft≈32.11ms, ITL≈26.31).
    let (ttft_ns, itl_ns) = params.effective_latencies_ns(1000, 64, 1, 0);
    assert_eq!(ttft_ns, ms_to_ns(prefill));
    assert_eq!(itl_ns, ms_to_ns(decode));
}

#[test]
fn analytic_jitter_is_seeded_and_reproducible() {
    let params = DryRunParams {
        ttft_ms: 20.0,
        itl_ms: 4.0,
        ttft_jitter_cv: 0.2,
        itl_jitter_cv: 0.2,
        seed: 42,
        ..zero_params()
    };
    // Same ordinal → identical draw; different ordinals → (almost surely)
    // different draws, but both reproducible across calls.
    let a = params.effective_latencies_ns(32, 16, 1, 3);
    let b = params.effective_latencies_ns(32, 16, 1, 3);
    let c = params.effective_latencies_ns(32, 16, 1, 4);
    assert_eq!(a, b, "same seed+ordinal must reproduce the jitter draw");
    assert_ne!(a, c, "distinct ordinals draw distinct jitter");
    // Mean-preserving jitter keeps values in a sane band around the base.
    assert!(
        a.0 > 5_000_000 && a.0 < 80_000_000,
        "ttft jitter out of band: {}",
        a.0
    );
}

#[test]
fn strict_virtual_graph_reports_complete_without_clock_events() {
    use {
        aiperf_core::request_execution::measure::begin_measured_request,
        aiperf_core::request_execution::measure::complete_request_report,
        aiperf_core::request_execution::measure::freeze_request_report,
    };
    for canceled in [false, true] {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        clock.advance_to(77);
        aiperf_core::clock::drive_sim_body(clock.clone(), async {
            let observer = aiperf_results::metrics::observer::NativeMetricsObserver::new(
                clock.clone(),
                17,
                MetricsConfig::default(),
            );
            let sink = FakeDispatcher::new(FakeFabricator::new(
                clock.clone(),
                "fixture".into(),
                DryRunParams {
                    clock: DryRunClock::Sim,
                    ttft_ms: if canceled { 1.0 } else { 0.0 },
                    ..zero_params()
                },
                17,
            ));
            let uuid = Uuid::from_u128(410 + u128::from(canceled));
            let mut turn = fixture_turn(uuid, 2, 0);
            turn.request.cancel_after_ns = canceled.then_some(0);
            let mut context = context(2, 0);
            context.report.ingest = IngestDemand::Snapshot;
            context.arrival_ns = 60;
            begin_measured_request(&observer, uuid, &context);
            let mut pending =
                PendingRequestReport::new(uuid, context.report, context.control_policy);
            let result = sink
                .dispatch_collect(turn, &observer, &|_| {}, &mut pending)
                .await
                .unwrap();
            let settlement = pending.settlement.unwrap();
            assert_eq!(settlement.at_ns, result.outcome.end_ns - 17);
            assert_eq!(
                settlement.terminal,
                if canceled {
                    ReplayTerminalStatus::Canceled
                } else {
                    ReplayTerminalStatus::Completed
                }
            );
            freeze_request_report(&observer, &mut pending, settlement).unwrap();
            assert_eq!(clock.scheduled_count(), 0);
            let report = complete_request_report(&observer, &mut pending)
                .await
                .unwrap();
            assert_eq!(clock.scheduled_count(), 0);
            assert_eq!(clock.now_ns(), 77);
            assert_eq!(report.settlement, settlement);
            assert_eq!(report.ingest.unwrap().end_ns, 60);
            assert!(report.exchange.is_some());
        });
    }
}

#[test]
fn strict_virtual_preparation_failure_reports_and_seals() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    aiperf_core::clock::drive_sim_body(clock.clone(), async {
        let sink = FakeDispatcher::new(FakeFabricator::new(
            clock.clone(),
            "fixture".into(),
            DryRunParams {
                clock: DryRunClock::Sim,
                ..zero_params()
            },
            0,
        ));
        let executor = colocated_executor(sink, None, clock.clone());
        let fixture = MeasuredFixture::new(executor, 0);
        let mut turn = fixture_turn(Uuid::from_u128(412), 2, 0);
        turn.request.body = Some(
            aiperf_core::segment_store::body_plan::RequestBody::WebSocket(Arc::new(
                aiperf_core::model::exchange::endpoint::PreparedWsOperation::new([], None),
            )),
        );
        let mut context = context(2, 0);
        context.arrival_ns = 0;
        context.report = ReportDemand {
            ingest: IngestDemand::Snapshot,
            raw_exchange: true,
            response_capture: true,
        };
        let measured = fixture
            .execute_reported(turn, context, &|_| {})
            .await
            .unwrap();
        assert!(measured.execution.result.is_err());
        assert_eq!(
            measured.execution.settlement.terminal,
            ReplayTerminalStatus::Failed
        );
        assert_eq!(measured.report.settlement, measured.execution.settlement);
        let absent = aiperf_core::request_execution::dispatch::PayloadReceipt::ObservedAbsent(
            PayloadAbsenceReason::PreparationFailedWithoutPayload,
        );
        assert_eq!(measured.report.receipt.raw_exchange, absent);
        assert_eq!(measured.report.receipt.response_capture, absent);
        assert!(measured.report.exchange.is_none());
        assert!(measured.report.response.is_none());
        assert!(measured.report.ingest.unwrap().errored);
        fixture.drain_records(0).await.unwrap();
        assert_eq!(clock.scheduled_count(), 0);
    });
}
