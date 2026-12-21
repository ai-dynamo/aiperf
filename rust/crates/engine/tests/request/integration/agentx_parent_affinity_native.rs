// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Source-derived SPAWN placement controls through prepared credit execution.

use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::RealClockAnchor;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata;
use aiperf_core::model::metrics::{MetricsConfig, ModelEndpoint};
use aiperf_core::registry::EndpointId;
use aiperf_core::request_execution::credit::{
    CreditCancellation, CreditResponses, CreditTransport, RoutedCredit,
};
use aiperf_core::request_execution::dispatch::{
    DispatchResult, Dispatcher, MeasuredContext, PendingRequestReport, PreparedTurn,
    RequestExecutor, RequestReportDelivery,
};
use aiperf_engine::request::turn_execution::integration_support::ThreadPerCoreProbe;
use anyhow::Result;
use async_trait::async_trait;
use tokio::sync::mpsc;
use uuid::Uuid;
use {
    aiperf_engine::request::turn_execution::ExecutionSinkBuilder,
    aiperf_engine::request::turn_execution::WorkerSink,
};

type AffinityObservations = Arc<Mutex<Vec<(String, Option<String>)>>>;

#[derive(Clone)]
struct AffinityBuilder {
    seen: AffinityObservations,
    held: Option<(Uuid, Arc<tokio::sync::Notify>)>,
}

struct AffinitySink {
    clock: Rc<dyn Clock>,
    builder: AffinityBuilder,
}

impl ExecutionSinkBuilder for AffinityBuilder {
    type Sink = AffinitySink;

    fn label(&self) -> &'static str {
        "agentx-affinity"
    }

    fn build_sink(&self, clock: Rc<dyn Clock>, _worker: usize) -> Result<Self::Sink> {
        Ok(AffinitySink {
            clock,
            builder: self.clone(),
        })
    }
}

#[async_trait(?Send)]
impl WorkerSink for AffinitySink {
    fn set_run_origin(&self, _origin_ns: i64) {}

    fn clock(&self) -> &dyn Clock {
        self.clock.as_ref()
    }

    fn inference_dimensions(&self, _turn: &TurnToSend) -> ModelEndpoint {
        ModelEndpoint::default()
    }

    fn supports_response_streaming(&self) -> bool {
        false
    }
}

#[async_trait(?Send)]
impl Dispatcher for AffinitySink {
    fn inference_dimensions(
        &self,
        _request: &aiperf_core::request_execution::Request,
    ) -> ModelEndpoint {
        ModelEndpoint::default()
    }

    async fn dispatch_collect(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        report.freeze_control(None).unwrap();
        let uuid = turn.request.uuid;
        self.builder
            .seen
            .lock()
            .unwrap()
            .push((turn.runtime_session_id, turn.request.x_correlation_id));
        if let Some((held, release)) = &self.builder.held
            && *held == uuid
        {
            release.notified().await;
        }
        observer.on_arrival(uuid, 0, 4, 2);
        observer.on_admit(uuid, 0, 0);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);
        Ok(DispatchResult {
            grpc_commit: None,
            provider_origin: None,
            outcome: TurnDispatchOutcome {
                completion_error:
                    aiperf_core::model::exchange::measure::observe::CompletionError::Absent,
                chat_capture: None,
                start_ns: 0,
                end_ns: 1,
                last_content_ns: None,
                terminal: ReplayTerminalStatus::Completed,
                response_text: String::new(),
                model_response:
                    aiperf_core::model::exchange::measure::ModelResponseMetadata::default(),
                prompt_tokens: None,
                completion_tokens: None,
                http: Default::default(),
            },
        })
    }
}

struct AffinityExecutor {
    probe: ThreadPerCoreProbe<AffinityBuilder>,
    owner: Rc<dyn RequestExecutor>,
    credits: Rc<dyn CreditTransport>,
}

fn executor(
    builder: AffinityBuilder,
) -> (
    AffinityExecutor,
    mpsc::UnboundedReceiver<RequestReportDelivery>,
) {
    let anchor = RealClockAnchor::now();
    let clock: Rc<dyn Clock> = RealClock::from_anchor(anchor);
    let probe = ThreadPerCoreProbe::new(builder, 8, clock.clone(), anchor, None).unwrap();
    let owner = probe.executor();
    let credits = owner.clone().credit_transport().unwrap();
    let executor = AffinityExecutor {
        probe,
        owner,
        credits,
    };
    let origin = clock.now_ns();
    executor.owner.set_run_origin(origin).unwrap();
    let reports = report_channel(executor.owner.as_ref(), origin);
    (executor, reports)
}

fn source_turn(session: &str, parent: Option<&str>, index: usize, count: usize) -> TurnToSend {
    let mut turn = scheduled_turn();
    let mut identity = [0_u8; 16];
    assert!(session.len() <= 15);
    identity[0] = u8::try_from(index + 1).unwrap();
    identity[1..1 + session.len()].copy_from_slice(session.as_bytes());
    turn.uuid = Uuid::from_bytes(identity);
    turn.session.conversation_id = session.to_owned();
    turn.session.x_correlation_id = session.to_owned();
    turn.session.backend = Rc::new(aiperf_workloads::multiturn::AuthoredTurnBackend {
        planned_turns: count,
        is_owner_managed: false,
    });
    turn.conversation_id = session.to_owned();
    turn.x_correlation_id = session.to_owned();
    turn.request_correlation_id = format!("wire-{session}");
    turn.turn_index = index;
    turn.num_turns = count;
    turn.parent_correlation_id = parent.map(str::to_owned);
    turn.is_spawn = parent.is_some();
    turn.root_correlation_id = parent.map(str::to_owned);
    turn
}

fn send(executor: &AffinityExecutor, turn: TurnToSend) -> Uuid {
    let uuid = turn.uuid;
    executor
        .credits
        .send_credit(RoutedCredit {
            turn: PreparedTurn::from_turn(turn, "model"),
            context: MeasuredContext {
                credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                arrival_ns: 0,
                input_length: 4,
                requested_output_length: 2,
                metadata: RequestMetricMetadata::default(),
                report: aiperf_core::request_execution::dispatch::ReportDemand {
                    ingest: aiperf_core::request_execution::dispatch::IngestDemand::None,
                    raw_exchange: false,
                    response_capture: false,
                },
                control_policy: control_policy(),
            },
            cancellation: CreditCancellation::none(),
            responses: CreditResponses::none(),
        })
        .unwrap();
    uuid
}

async fn returns(executor: &AffinityExecutor, count: usize) -> HashMap<Uuid, usize> {
    let mut workers = HashMap::new();
    while workers.len() < count {
        let report = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            executor.credits.next_credit_report(),
        )
        .await
        .unwrap()
        .unwrap();
        assert!(workers.insert(report.uuid, report.worker).is_none());
    }
    workers
}

async fn live_parent_case(
    root: &str,
    parent_index: usize,
    parent_count: usize,
    children: &[(&str, usize, usize)],
) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let (executor, mut reports) = executor(AffinityBuilder {
        seen: seen.clone(),
        held: None,
    });
    let parent = send(
        &executor,
        source_turn(root, None, parent_index, parent_count),
    );
    let parent_worker = returns(&executor, 1).await[&parent];
    let ids = children
        .iter()
        .map(|(id, index, count)| send(&executor, source_turn(id, Some(root), *index, *count)))
        .collect::<Vec<_>>();
    let workers = returns(&executor, ids.len()).await;
    let (sealed, ready) = tokio::join!(
        executor.owner.seal_reports(),
        accept_reports(&mut reports, ids.len() + 1)
    );
    sealed.unwrap();
    assert_eq!(ready.len(), ids.len() + 1);
    executor.owner.shutdown().await.unwrap();
    let actual = ids.iter().map(|id| workers[id]).collect::<BTreeSet<_>>();
    assert_eq!(
        actual,
        BTreeSet::from([parent_worker]),
        "live direct-parent affinity"
    );
    let identities = seen.lock().unwrap();
    for (id, _, _) in children {
        assert!(identities.iter().any(|(session, wire)| session == id
            && wire.as_deref() == Some(format!("wire-{id}").as_str())));
    }
}

#[tokio::test(flavor = "current_thread")]
async fn agentx_117e_live_parent_six_children_share_worker() {
    // Retained source: 117e parent has 51 turns; declaration22 and snapshot23
    // are nonfinal. Child cursors/counts retain original positions.
    live_parent_case(
        "117e",
        23,
        51,
        &[
            ("117e-004", 3, 7),
            ("117e-005", 0, 42),
            ("117e-006", 0, 16),
            ("117e-007", 0, 26),
            ("117e-008", 0, 20),
            ("117e-009", 0, 30),
        ],
    )
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn agentx_12bd_live_parent_two_children_share_worker() {
    // Retained source: declaring parent turn2 of5 is nonfinal.
    live_parent_case("12bd", 2, 5, &[("12bd-001", 0, 18), ("12bd-002", 0, 13)]).await;
}

#[tokio::test(flavor = "current_thread")]
async fn agentx_rootless_0470_does_not_create_parent_affinity() {
    let (executor, mut reports) = executor(AffinityBuilder {
        seen: Arc::default(),
        held: None,
    });
    let ids = [21, 12, 2, 9, 41, 8, 38]
        .into_iter()
        .enumerate()
        .map(|(index, count)| {
            send(
                &executor,
                source_turn(&format!("0470-{index}"), Some("0470"), 0, count),
            )
        })
        .collect::<Vec<_>>();
    let workers = returns(&executor, 7).await;
    let (sealed, ready) = tokio::join!(
        executor.owner.seal_reports(),
        accept_reports(&mut reports, 7)
    );
    sealed.unwrap();
    assert_eq!(ready.len(), 7);
    executor.owner.shutdown().await.unwrap();
    assert_eq!(
        ids.iter()
            .map(|id| workers[id])
            .collect::<BTreeSet<_>>()
            .len(),
        7
    );
    assert_eq!(executor.probe.close_routed_session("0470").unwrap(), None);
}

#[tokio::test(flavor = "current_thread")]
async fn agentx_final_spawn_parent_evicts_before_parent_return() {
    let release = Arc::new(tokio::sync::Notify::new());
    let final_turn = source_turn("0470-final", None, 53, 54);
    let final_id = final_turn.uuid;
    let (executor, mut reports) = executor(AffinityBuilder {
        seen: Arc::default(),
        held: Some((final_id, release.clone())),
    });
    let parent = send(&executor, source_turn("0470-final", None, 52, 54));
    let parent_worker = returns(&executor, 1).await[&parent];
    send(&executor, final_turn);
    let children =
        ["late-a", "late-b"].map(|id| send(&executor, source_turn(id, Some("0470-final"), 0, 2)));
    let workers = returns(&executor, 2).await;
    release.notify_one();
    let returned = returns(&executor, 1).await;
    let (sealed, ready) = tokio::join!(
        executor.owner.seal_reports(),
        accept_reports(&mut reports, 4)
    );
    sealed.unwrap();
    assert_eq!(ready.len(), 4);
    executor.owner.shutdown().await.unwrap();
    assert!(returned.contains_key(&final_id));
    assert!(children.iter().all(|id| workers[id] != parent_worker));
    assert_ne!(workers[&children[0]], workers[&children[1]]);
    assert_eq!(
        executor.probe.close_routed_session("0470-final").unwrap(),
        None
    );
}

#[tokio::test(flavor = "current_thread")]
async fn agentx_spawn_own_session_survives_parent_final_then_releases_on_own_final() {
    let release = Arc::new(tokio::sync::Notify::new());
    let final_parent = source_turn("owner-root", None, 1, 2);
    let final_id = final_parent.uuid;
    let seen = Arc::new(Mutex::new(Vec::new()));
    let (executor, mut reports) = executor(AffinityBuilder {
        seen: seen.clone(),
        held: Some((final_id, release.clone())),
    });
    let parent = send(&executor, source_turn("owner-root", None, 0, 2));
    let parent_worker = returns(&executor, 1).await[&parent];
    let spawn = |index| {
        let mut turn = source_turn("owner-child", Some("owner-root"), index, 3);
        turn.is_spawn = true;
        turn
    };
    let child = send(&executor, spawn(0));
    let child_worker = returns(&executor, 1).await[&child];
    send(&executor, final_parent);
    let continuation = send(&executor, spawn(1));
    let continuing_worker = returns(&executor, 1).await[&continuation];
    release.notify_one();
    let parent_return = returns(&executor, 1).await;
    let final_child = send(&executor, spawn(2));
    let final_worker = returns(&executor, 1).await[&final_child];
    let (sealed, ready) = tokio::join!(
        executor.owner.seal_reports(),
        accept_reports(&mut reports, 5)
    );
    sealed.unwrap();
    assert_eq!(ready.len(), 5);
    executor.owner.shutdown().await.unwrap();
    assert!(parent_return.contains_key(&final_id));
    assert_eq!(child_worker, parent_worker);
    assert_eq!(continuing_worker, parent_worker);
    assert_eq!(final_worker, parent_worker);
    assert_eq!(
        executor.probe.close_routed_session("owner-root").unwrap(),
        None
    );
    assert_eq!(
        executor.probe.close_routed_session("owner-child").unwrap(),
        None
    );
    let identities = seen.lock().unwrap();
    assert_eq!(
        identities
            .iter()
            .filter(|(session, wire)| session == "owner-child"
                && wire.as_deref() == Some("wire-owner-child"))
            .count(),
        3
    );
}

fn control_policy() -> aiperf_core::request_execution::dispatch::OperationControlPolicy {
    aiperf_core::request_execution::dispatch::OperationControlPolicy {
        context_overflow_substrings: Arc::from([]),
        classify_context_overflow: aiperf_workloads::agentx::scenario::is_context_overflow_response,
    }
}

fn report_channel(
    executor: &dyn RequestExecutor,
    origin: i64,
) -> mpsc::UnboundedReceiver<RequestReportDelivery> {
    let (sender, receiver) = mpsc::unbounded_channel();
    executor
        .configure_measurement(MetricsConfig::default(), origin, sender)
        .unwrap();
    receiver
}

async fn accept_reports(
    receiver: &mut mpsc::UnboundedReceiver<RequestReportDelivery>,
    expected: usize,
) -> Vec<aiperf_core::request_execution::dispatch::ReadyRequestReport> {
    let mut seen = std::collections::HashSet::new();
    let mut reports = Vec::with_capacity(expected);
    for _ in 0..expected {
        let delivery = receiver
            .recv()
            .await
            .expect("accepted report was delivered");
        assert!(
            seen.insert(delivery.uuid),
            "report UUID was delivered twice"
        );
        let receipt = delivery
            .result
            .as_ref()
            .map(|ready| ready.receipt)
            .map_err(Clone::clone);
        delivery
            .accepted
            .send(receipt)
            .expect("backend retained report acknowledgement");
        reports.push(delivery.result.expect("request report completed"));
    }
    reports
}

/// An ordinary scheduled turn for the phase-cancellation witness below.
fn scheduled_turn() -> TurnToSend {
    TurnToSend {
        cache_bust: None,
        is_spawn: false,
        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        uuid: Uuid::new_v4(),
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
        request_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
        request_parameters: aiperf_core::model::exchange::query::QueryParams::new(),
        endpoint_path: None,
        endpoint: aiperf_core::model::exchange::credit::TurnEndpoint::Prepared(
            PreparedEndpointReference {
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
        data_policy: aiperf_core::model::exchange::credit::TurnDataPolicy::ordinary(),
        response_capture: aiperf_core::model::exchange::transport::ResponseCapture::Auto,
        cancel_after_ns: None,
        url_index: None,
        deferred_body: false,
        session: aiperf_core::dispatch::turn::SampledSession {
            conversation_id: "conversation".to_string(),
            x_correlation_id: "session".to_string(),
            backend: Rc::new(aiperf_workloads::multiturn::AuthoredTurnBackend {
                planned_turns: 1,
                is_owner_managed: false,
            }),
        },
        generate: None,
        source_kind: None,
        replay_source: None,
        agent_depth: 0,
        parent_correlation_id: None,
        root_correlation_id: None,
        accounting: aiperf_core::model::exchange::credit::TurnAccounting::Session,
        cache_bust_marker: None,
        cache_bust_target: None,
        outside_slice: false,
        slice_lane: None,
        output_token_limit_override: None,
        current_turn_boundary: None,
    }
}
