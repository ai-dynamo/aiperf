// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual native HTTP credit execution, cancellation and liveness proofs.

use std::collections::VecDeque;
use std::sync::Arc;

use aiperf_core::clock::RealClock;
use aiperf_core::clock::RealClockAnchor;
use aiperf_core::endpoints::{EndpointRegistry, PreparedEndpointTable, RawEndpointConfig};
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::model::metrics::MetricsConfig;
use aiperf_core::registry::EndpointId;
use aiperf_core::request_execution::RequestExecutor;
use tokio::sync::Notify;

use aiperf_core::clock::Clock;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_engine::kernel::output_worker::RecordLanePaths;
use aiperf_engine::phase::phase_runtime::run_scheduled_workload_with_processors;
use aiperf_workloads::routing::events::CreditReturnKind;
use aiperf_workloads::routing::ids::{CorrelationId, CreditId, Tick};
use aiperf_workloads::scheduling::credit_work::*;
use aiperf_workloads::scheduling::scheduled::Workload;
use aiperf_workloads::timing::StopConfig;
use anyhow::Result;
use async_trait::async_trait;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use {
    aiperf_core::endpoints::PreparedEndpointTableFactory,
    aiperf_engine::request::turn_execution::ExecutionBackendConfig,
    aiperf_engine::request::turn_execution::ExecutionTransportPolicy,
    aiperf_engine::request::turn_execution::HttpExecutionFactory,
    aiperf_engine::request::turn_execution::RequestExecutorFactory,
};
use {
    aiperf_engine::capture::execute::capture_service::CaptureService,
    aiperf_engine::capture::execute::capture_service::CaptureServiceRequest,
    aiperf_engine::capture::execute::capture_service::RunCapturePolicy,
};

const MODEL: &str = "fixture-model";

/// Worker-local `chat` table bound to the in-process mock.
struct ChatEndpointTableFactory {
    registry: EndpointRegistry,
    url: String,
}

impl PreparedEndpointTableFactory for ChatEndpointTableFactory {
    fn prepare_worker(&self) -> Result<PreparedEndpointTable> {
        let endpoint = self.registry.prepare(
            &EndpointId::new("chat")?,
            RawEndpointConfig {
                urls: vec![self.url.clone()],
                streaming: true,
                use_server_token_count: true,
                ..RawEndpointConfig::default()
            },
        )?;
        let mut table = PreparedEndpointTable::new();
        assert_eq!(table.push(endpoint)?, EndpointKey::from_index(0));
        Ok(table)
    }
}

/// A stand-in controller on the far side of the seam.
///
/// It is a *scripted issuer*, not a fake lane: it hands out real
/// [`ControllerCredit`]s, observes the real terminal events the driver
/// reports, and releases a session's next turn after any terminal the worker
/// reports for an issued turn — `Normal`, failed or cancelled — unless the
/// conversation ended on truncation or the worker refused the credit before
/// issuing it: the same release rule `ControllerCreditIssuer` applies.
/// Ordinals are offset by a base no local derivation could produce, so a
/// record stamped locally cannot pass.
struct ScriptedController {
    pending: RefCell<VecDeque<ControllerWorkCommand>>,
    events: RefCell<Vec<WorkerCreditEvent>>,
    phase_entries: RefCell<Vec<u32>>,
    /// Issue order, for the ordinal each credit was stamped with.
    issued: RefCell<Vec<(CreditId, String, u32, u64)>>,
    turns_per_conversation: u32,
    next_credit: Cell<u64>,
    outstanding: Cell<u64>,
    ordinal_base: u64,
    wake: Notify,
    reported: Notify,
}

impl ScriptedController {
    /// Issue root credits for `conversations`, then follow each session to
    /// `turns_per_conversation`.
    fn new(conversations: u64, turns_per_conversation: u32, ordinal_base: u64) -> Rc<Self> {
        let controller = Rc::new(Self {
            pending: RefCell::new(VecDeque::new()),
            events: RefCell::new(Vec::new()),
            phase_entries: RefCell::new(Vec::new()),
            issued: RefCell::new(Vec::new()),
            turns_per_conversation,
            next_credit: Cell::new(0),
            outstanding: Cell::new(0),
            ordinal_base,
            wake: Notify::new(),
            reported: Notify::new(),
        });
        for index in 0..conversations {
            controller.issue(format!("session-{index}"), index, 0);
        }
        controller
    }

    fn issue(&self, session: String, conversation_index: u64, turn_index: u32) {
        let credit = CreditId(self.next_credit.get());
        self.next_credit.set(credit.0 + 1);
        let dispatch_ordinal = {
            let mut issued = self.issued.borrow_mut();
            let ordinal = self.ordinal_base + issued.len() as u64;
            issued.push((credit, session.clone(), turn_index, conversation_index));
            ordinal
        };
        self.outstanding.set(self.outstanding.get() + 1);
        self.enqueue(ControllerWorkCommand::Credit(Box::new(ControllerCredit {
            execution_phase: 0,
            profiling: true,
            cache_bust: None,
            credit,
            x_correlation_id: CorrelationId::from(session),
            conversation_index,
            turn_index,
            is_final_turn: turn_index + 1 >= self.turns_per_conversation,
            dispatch_ordinal,
            phase_credit_index: credit.0,
            dispatched_utc_ns: None,
            agentic: None,
            graph_loop: None,
        })));
    }

    fn enqueue(&self, command: ControllerWorkCommand) {
        self.pending.borrow_mut().push_back(command);
        self.wake.notify_one();
    }

    async fn wait_for_reports(&self, predicate: impl Fn(&[WorkerCreditEvent]) -> bool) {
        loop {
            let reported = self.reported.notified();
            if predicate(&self.events.borrow()) {
                return;
            }
            reported.await;
        }
    }

    /// The ordinal this controller stamped on the credit for `session`/`turn`.
    fn ordinal_for(&self, session: &str, turn_index: u32) -> u64 {
        let issued = self.issued.borrow();
        let position = issued
            .iter()
            .position(|(_, name, turn, _)| name == session && *turn == turn_index)
            .expect("a credit for this session and turn");
        self.ordinal_base + position as u64
    }

    fn returns(&self) -> Vec<(CreditId, CreditReturnKind)> {
        self.events
            .borrow()
            .iter()
            .filter_map(|event| match event {
                WorkerCreditEvent::Return { credit, kind, .. } => Some((*credit, *kind)),
                _ => None,
            })
            .collect()
    }
}

#[async_trait(?Send)]
impl CreditWorkSource for ScriptedController {
    fn enter_phase(&self, phase: u32) -> Result<()> {
        assert!(self.events.borrow().is_empty());
        self.phase_entries.borrow_mut().push(phase);
        Ok(())
    }

    async fn recv(&self) -> Result<Option<ControllerWorkCommand>> {
        assert!(!self.phase_entries.borrow().is_empty());
        loop {
            if let Some(command) = self.pending.borrow_mut().pop_front() {
                return Ok(Some(command));
            }
            self.wake.notified().await;
        }
    }

    async fn report(&self, event: WorkerCreditEvent) -> Result<()> {
        if let WorkerCreditEvent::Return {
            credit,
            kind,
            end_conversation_on_truncation,
            completion_error,
            ..
        } = &event
        {
            let settled = self
                .issued
                .borrow()
                .iter()
                .find(|(id, _, _, _)| id == credit)
                .map(|(_, session, turn, conversation)| (session.clone(), *turn, *conversation));
            // Same release rule as the real issuer: every reported terminal
            // continues the session unless truncation policy retired the
            // conversation or the worker refused the credit before issuing it.
            if let Some((session, turn_index, conversation_index)) = settled
                && !*end_conversation_on_truncation
                && !aiperf_workloads::routing::events::is_refusal_before_issue(
                    *kind,
                    *completion_error,
                )
                && turn_index + 1 < self.turns_per_conversation
            {
                self.issue(session, conversation_index, turn_index + 1);
            }
            self.outstanding
                .set(self.outstanding.get().saturating_sub(1));
            if self.outstanding.get() == 0 {
                self.enqueue(ControllerWorkCommand::Shutdown);
            }
        }
        self.events.borrow_mut().push(event);
        self.reported.notify_one();
        Ok(())
    }

    fn worker_slots(&self) -> u32 {
        1
    }
}

/// Everything a worker group needs to execute a credit for real: a live
/// HTTP endpoint, the production executor, and the production capture.
struct Harness {
    capture: Rc<aiperf_engine::capture::execute::capture::RunCapture>,
    dispatcher: Rc<dyn aiperf_workloads::scheduling::scheduled::TurnDispatcher>,
    reports: Rc<aiperf_engine::capture::execute::capture_service::reports::CaptureReportPump>,
    backend: Rc<dyn RequestExecutor>,
    clock: Rc<dyn Clock>,
    ledger: Rc<ControllerOrdinalLedger>,
}

async fn harness(base_url: &str) -> Harness {
    harness_with_workers(base_url, 1).await
}

async fn harness_with_workers(base_url: &str, workers: usize) -> Harness {
    let anchor = RealClockAnchor::now();
    let clock: Rc<dyn Clock> = RealClock::from_anchor(anchor);
    let backend = HttpExecutionFactory
        .build(ExecutionBackendConfig {
            workers,
            coordinator_clock: clock.clone(),
            real_clock_anchor: anchor,
            base_urls: vec![base_url.to_owned()],
            model: MODEL.to_owned(),
            transport: ExecutionTransportPolicy::default(),
            prepared_endpoints: Some(Arc::new(ChatEndpointTableFactory {
                registry: EndpointRegistry::builtin().unwrap(),
                url: base_url.to_owned(),
            })),
            credit_materializer: None,
            virtual_worker_width: None,
            worker_labels: None,
            token_accounting: None,
            content_server_base: None,
        })
        .expect("http execution backend");
    let origin_ns = clock.now_ns();
    backend.set_run_origin(origin_ns).unwrap();
    let ledger = Rc::new(ControllerOrdinalLedger::new());
    let prepared = CaptureService::build(CaptureServiceRequest {
        request_checkpoint: None,
        output_worker: None,
        selected_outputs: None,
        profile_contract:
            aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
        clock: clock.clone(),
        origin_ns,
        metrics_config: MetricsConfig::default(),
        policy: RunCapturePolicy {
            is_raw_enabled: false,
            needs_live_record: false,
            needs_adaptive_record: false,
            is_exact_fold: false,
            drops_agentic_overflow_records: false,
        },
        issuance: Rc::new(ControllerIssuedOrdinals::new(ledger.clone())),
        phase_ordinal_bases: HashMap::new(),
        lane_paths: RecordLanePaths::default(),
        execution_backend: backend.clone(),
        model: MODEL.to_owned(),
        worker_label: Some(Arc::from("rust-0")),
        prefix_cache_lookup: None,
    })
    .expect("capture service")
    .into_probe_parts();
    Harness {
        capture: prepared.capture,
        dispatcher: prepared.dispatcher,
        reports: prepared.reports,
        backend,
        clock,
        ledger,
    }
}

/// Use the production label processor: a controller capture needs the
/// configured phase and local credit id, not just transport measurements.
fn capture_processors(
    harness: &Harness,
) -> Vec<Rc<dyn aiperf_core::model::exchange::dispatch::TurnRecordProcessor>> {
    vec![Rc::new(
        aiperf_engine::capture::execute::capture::CapturePhaseProcessor {
            capture: harness.capture.clone(),
            phase: aiperf_core::model::metrics::Phase::Profiling,
            identity: aiperf_workloads::scheduling::phase_identity::PhaseIdentity {
                phase_index: 0,
                authored_phase_index: Some(0),
                phase_name: "profiling".to_owned(),
                phase_kind: aiperf_workloads::timing::PhaseKind::Profiling,
                profiling_index: Some(0),
            },
            has_credit_timestamp: true,
            fanout: None,
        },
    )]
}

/// Run `workload` through the production scheduled phase runtime and return
/// the coordinator's finished records.
async fn run_to_records(
    harness: &Harness,
    workload: Rc<dyn Workload>,
) -> Vec<aiperf_core::model::metrics::captured::CapturedRecord> {
    let report = run_scheduled_workload_with_processors(
        workload,
        harness.clock.clone(),
        harness.clock.now_ns(),
        harness.dispatcher.clone(),
        StopConfig::default(),
        false,
        aiperf_workloads::scheduling::scheduled::ScheduledAncillaryPolicies::default(),
        capture_processors(harness),
    )
    .await
    .expect("the credit-driven phase completes");
    let issued_times: HashMap<_, _> = report
        .turns
        .iter()
        .map(|turn| (turn.uuid, turn.issued_offset_ns))
        .collect();
    harness
        .reports
        .seal_reports()
        .await
        .expect("sealed reports");
    let drained = harness
        .backend
        .drain_records(harness.clock.now_ns())
        .expect("drained worker records");
    harness.backend.shutdown().await.expect("backend shutdown");
    harness
        .capture
        .finish_for_probe(&issued_times, drained)
        .expect("finished records")
}

/// Same as [`run_to_records`], but with the phase's credit-dispatch
/// placement enabled — the production shape for a worker group whose
/// execution backend places across its own threads.
async fn run_to_records_with_credit_dispatch(
    harness: &Harness,
    workload: Rc<dyn Workload>,
) -> Vec<aiperf_core::model::metrics::captured::CapturedRecord> {
    use aiperf_workloads::timing::{PhaseConfig, PhaseKind};
    use {
        aiperf_workloads::scheduled_phase::runtime::ScheduledPhasePlan,
        aiperf_workloads::scheduled_phase::runtime::run_scheduled_phases,
    };

    let plan = ScheduledPhasePlan::new(
        PhaseConfig::new("profiling", PhaseKind::Profiling, StopConfig::default()),
        workload,
        aiperf_workloads::scheduling::scheduled::ScheduledAncillaryPolicies::default(),
    )
    .with_start_ns(harness.clock.now_ns())
    .with_credit_dispatch(true)
    .with_record_processors(capture_processors(harness));
    let observer: Rc<dyn aiperf_workloads::timing::PhaseObserver> =
        Rc::new(aiperf_workloads::timing::NoopPhaseObserver);
    let mut result = run_scheduled_phases(
        vec![plan],
        harness.clock.clone(),
        harness.dispatcher.clone(),
        observer,
        aiperf_results::metrics::native_report_observer_factory(),
    )
    .await
    .expect("the credit-driven phase completes");
    let report = result.reports.pop().expect("one phase report").report;
    let issued_times: HashMap<_, _> = report
        .turns
        .iter()
        .map(|turn| (turn.uuid, turn.issued_offset_ns))
        .collect();
    harness
        .reports
        .seal_reports()
        .await
        .expect("sealed reports");
    let drained = harness
        .backend
        .drain_records(harness.clock.now_ns())
        .expect("drained worker records");
    harness.backend.shutdown().await.expect("backend shutdown");
    harness
        .capture
        .finish_for_probe(&issued_times, drained)
        .expect("finished records")
}

/// The production dispatcher with a settable local-worker-loss count.
///
/// Everything else is forwarded untouched, so the workload still runs real
/// requests through the real capture: only the placement's answer to "have
/// you lost a worker thread" is under the test's control, because the real
/// answer requires killing an OS thread inside the execution backend
/// (covered on its own, in `turn_execution`'s
/// `an_unexpectedly_lost_worker_is_counted_exactly_once`).
struct LosingDispatcher {
    inner: Rc<dyn aiperf_workloads::scheduling::scheduled::TurnDispatcher>,
    losses: Cell<u64>,
}

#[async_trait(?Send)]
impl aiperf_workloads::scheduling::scheduled::TurnDispatcher for LosingDispatcher {
    fn supports_response_streaming(&self) -> bool {
        self.inner.supports_response_streaming()
    }

    fn inference_dimensions(
        &self,
        turn: &TurnToSend,
    ) -> aiperf_core::model::metrics::ModelEndpoint {
        self.inner.inference_dimensions(turn)
    }

    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> Result<aiperf_core::model::exchange::measure::observe::TurnDispatchOutcome> {
        self.inner
            .dispatch_turn(turn, observer, on_first_token)
            .await
    }

    fn credit_transport(
        &self,
    ) -> Option<&dyn aiperf_workloads::scheduling::scheduled::TurnCreditTransport> {
        self.inner.credit_transport().map(|_| self as _)
    }
}

#[async_trait(?Send)]
impl aiperf_workloads::scheduling::scheduled::TurnCreditTransport for LosingDispatcher {
    fn send_credit(
        &self,
        turn: TurnToSend,
        cancellation: aiperf_core::request_execution::credit::CreditCancellation,
        responses: aiperf_core::request_execution::credit::CreditResponses,
    ) -> Result<()> {
        self.inner
            .credit_transport()
            .expect("native credit transport")
            .send_credit(turn, cancellation, responses)
    }

    async fn next_credit_report(
        &self,
    ) -> Option<aiperf_workloads::scheduling::scheduled::TurnCreditReport> {
        self.inner
            .credit_transport()
            .expect("native credit transport")
            .next_credit_report()
            .await
    }

    fn cancel_credits(&self) {
        self.inner
            .credit_transport()
            .expect("native credit transport")
            .cancel_credits();
    }

    fn local_worker_losses(&self) -> u64 {
        self.losses.get()
    }
}

fn local<F: std::future::Future>(future: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(tokio::task::LocalSet::new().run_until(future))
}

/// The whole point of this module: credits the controller names become real
/// HTTP requests, produce real records, and those records carry the
/// CONTROLLER's dispatch ordinal rather than one derived locally.
///
/// Multi-turn on purpose — a continuation is the case a worker group cannot
/// reconstruct from a conversation index alone, so it exercises the parked
/// continuation path rather than only the root-turn one.
#[test]
fn controller_issued_credits_execute_real_requests_and_carry_controller_ordinals() {
    const CONVERSATIONS: u64 = 3;
    const TURNS: u32 = 2;
    // No local derivation could produce ordinals in this range, so a record
    // carrying one proves the controller's stamp reached it.
    const ORDINAL_BASE: u64 = 5_000;

    local(async {
        let base_url = crate::phase_integration::controller_credit_fixtures::spawn_mock().await;
        let harness = harness(&base_url).await;
        let controller = ScriptedController::new(CONVERSATIONS, TURNS, ORDINAL_BASE);
        let source = crate::phase_integration::controller_credit_fixtures::position_addressed_multi_turn_source(
            CONVERSATIONS as usize,
            TURNS as usize,
            MODEL,
        )
        .await;
        let workload = Rc::new(
            ControllerCreditWorkload::new(
                controller.clone(),
                source,
                harness.ledger.clone(),
                harness.clock.clone(),
                0,
            )
            .expect("a position-addressed source is accepted"),
        );

        let records = run_to_records(&harness, workload.clone()).await;

        assert_eq!(*controller.phase_entries.borrow(), vec![0]);
        let expected = (CONVERSATIONS * u64::from(TURNS)) as usize;
        assert_eq!(
            workload.outcome(),
            CreditConsumerOutcome {
                executed: expected as u64,
                rejected: 0,
                cancelled: 0,
            },
        );
        assert_eq!(workload.stop_reason(), Some(CreditConsumerStop::Shutdown));
        assert_eq!(records.len(), expected, "every credit produced a record");

        // Real requests: the mock's authoritative usage reached the record,
        // and nothing errored.
        for record in &records {
            assert!(
                !record.ingest.errored && !record.ingest.canceled,
                "a controller-issued credit failed: {:?}",
                record.ingest
            );
        }

        // Every record carries the controller's ordinal for its own turn.
        for record in &records {
            let session = record.x_correlation_id.clone();
            let turn = record.ingest.turn_index;
            let expected_ordinal = controller.ordinal_for(&session, turn) as usize;
            assert_eq!(
                record.ingest.request_index,
                Some(expected_ordinal),
                "{session} turn {turn} was stamped with a locally-derived ordinal",
            );
            assert_eq!(record.ingest.global_dispatch_index, Some(expected_ordinal));
            let phase_credit_index = controller
                .issued
                .borrow()
                .iter()
                .position(|(_, name, index, _)| name == &session && *index == turn)
                .unwrap() as u64;
            assert_eq!(record.ingest.session_num, phase_credit_index);
        }
        // ...and those ordinals are exactly the controller's dense span, so
        // the merge's tiling precondition still holds.
        let mut ordinals: Vec<_> = records
            .iter()
            .filter_map(|record| record.ingest.request_index)
            .collect();
        ordinals.sort_unstable();
        assert_eq!(
            ordinals,
            (ORDINAL_BASE as usize..ORDINAL_BASE as usize + expected).collect::<Vec<_>>(),
        );

        // Every credit settled exactly once, normally.
        let returns = controller.returns();
        assert_eq!(returns.len(), expected);
        assert!(
            returns
                .iter()
                .all(|(_, kind)| *kind == CreditReturnKind::Normal)
        );
        let settled: std::collections::BTreeSet<_> =
            returns.iter().map(|(credit, _)| credit.0).collect();
        assert_eq!(settled.len(), expected, "a credit settled twice");

        // Lifecycle bookends, in order. The baseline-RTT probe pings interleave
        // with them: the driver queues the first ping behind `Connected` and
        // ahead of the dispatchability announcement, mirroring the oracle's
        // fire-and-forget probe start behind `WorkerConnected`
        // (`worker.py:840-853`). Those probe frames are not lifecycle bookends,
        // so the assertions below ignore them.
        let events = controller.events.borrow();
        let lifecycle: Vec<&WorkerCreditEvent> = events
            .iter()
            .filter(|event| {
                !matches!(
                    event,
                    WorkerCreditEvent::TimePing { .. } | WorkerCreditEvent::Pong { .. }
                )
            })
            .collect();
        assert!(matches!(
            lifecycle.first().copied(),
            Some(WorkerCreditEvent::Connected { worker_slots: 1 })
        ));
        assert!(matches!(
            lifecycle.get(1).copied(),
            Some(WorkerCreditEvent::Dispatchable(true))
        ));
        assert!(matches!(
            lifecycle.last().copied(),
            Some(WorkerCreditEvent::Dispatchable(false))
        ));
    });
}

/// Truncation policy is exercised over real HTTP and the real terminal-return
/// boundary in both directions: enabled retires the conversation, disabled
/// preserves the normal continuation path.
#[test]
fn controller_routed_truncation_policy_controls_continuation() {
    for end_on_truncation in [false, true] {
        local(async {
            let base_url =
                crate::phase_integration::controller_credit_fixtures::spawn_truncating_mock().await;
            let harness = harness(&base_url).await;
            let controller = ScriptedController::new(1, 2, 0);
            let source =
                crate::phase_integration::controller_credit_fixtures::position_addressed_multi_turn_source_with_policy(
                    1,
                    2,
                    MODEL,
                    end_on_truncation,
                )
                .await;
            let workload = Rc::new(
                ControllerCreditWorkload::new(
                    controller.clone(),
                    source,
                    harness.ledger.clone(),
                    harness.clock.clone(),
                    0,
                )
                .expect("a position-addressed source is accepted"),
            );

            let records = run_to_records(&harness, workload.clone()).await;
            let expected = if end_on_truncation { 1 } else { 2 };
            assert_eq!(records.len(), expected);
            assert_eq!(workload.outcome().executed, expected as u64);
            assert_eq!(controller.issued.borrow().len(), expected);
            assert!(records.iter().all(|record| !record.ingest.errored));

            let truncation_returns: Vec<bool> = controller
                .events
                .borrow()
                .iter()
                .filter_map(|event| match event {
                    WorkerCreditEvent::Return {
                        end_conversation_on_truncation,
                        ..
                    } => Some(*end_conversation_on_truncation),
                    _ => None,
                })
                .collect();
            assert_eq!(
                truncation_returns,
                if end_on_truncation {
                    vec![true]
                } else {
                    vec![false, false]
                }
            );
        });
    }
}

/// A continuation whose predecessor this group never ran cannot be
/// reconstructed from a conversation index, so it must be refused and
/// settled rather than guessed at — otherwise the controller's in-flight
/// ledger leaks and its loop parks on an event that cannot arrive.
#[test]
fn a_continuation_this_group_never_ran_is_returned_failed() {
    local(async {
        let base_url = crate::phase_integration::controller_credit_fixtures::spawn_mock().await;
        let harness = harness(&base_url).await;
        let controller = ScriptedController::new(0, 2, 0);
        // A turn-1 credit with no turn-0 predecessor on this group.
        controller.issue("session-orphan".to_owned(), 0, 1);
        let source =
            crate::phase_integration::controller_credit_fixtures::position_addressed_multi_turn_source(2, 2, MODEL)
                .await;
        let workload = Rc::new(
            ControllerCreditWorkload::new(
                controller.clone(),
                source,
                harness.ledger.clone(),
                harness.clock.clone(),
                0,
            )
            .expect("source"),
        );

        let records = run_to_records(&harness, workload.clone()).await;

        assert!(records.is_empty(), "nothing was dispatched");
        assert_eq!(
            workload.outcome(),
            CreditConsumerOutcome {
                executed: 0,
                rejected: 1,
                cancelled: 0,
            },
        );
        assert_eq!(
            controller.returns(),
            vec![(CreditId(0), CreditReturnKind::Failed)],
            "the refused credit must still be settled"
        );
        // A refused credit claims no ordinal, so a later real turn's
        // `flat_local` still lines up with the ledger.
        assert!(harness.ledger.is_empty());
    });
}

/// `conversation_index` arrives over the controller wire and feeds a
/// seeded sampler's linear replay of every position up to it. A credit
/// naming an index past this worker group's own resolved corpus must be
/// refused and settled -- not spin the sampler toward a
/// resource-exhaustion draw.
#[test]
fn a_conversation_index_past_corpus_capacity_is_returned_failed() {
    local(async {
        let base_url = crate::phase_integration::controller_credit_fixtures::spawn_mock().await;
        let harness = harness(&base_url).await;
        let controller = ScriptedController::new(0, 1, 0);
        // This worker group's corpus has 2 conversations (positions 0-1);
        // name a root turn at position 2.
        controller.issue("session-oob".to_owned(), 2, 0);
        let source =
            crate::phase_integration::controller_credit_fixtures::position_addressed_multi_turn_source(2, 1, MODEL)
                .await;
        let workload = Rc::new(
            ControllerCreditWorkload::new(
                controller.clone(),
                source,
                harness.ledger.clone(),
                harness.clock.clone(),
                0,
            )
            .expect("source"),
        );

        let records = run_to_records(&harness, workload.clone()).await;

        assert!(records.is_empty(), "nothing was dispatched");
        assert_eq!(
            workload.outcome(),
            CreditConsumerOutcome {
                executed: 0,
                rejected: 1,
                cancelled: 0,
            },
        );
        assert_eq!(
            controller.returns(),
            vec![(CreditId(0), CreditReturnKind::Failed)],
            "the out-of-range credit must still be settled"
        );
    });
}

/// Liveness: a ping is answered with the controller's own tick echoed back,
/// and the lane keeps executing afterwards.
#[test]
fn a_ping_is_answered_with_a_pong_echoing_the_controller_tick() {
    local(async {
        let base_url = crate::phase_integration::controller_credit_fixtures::spawn_mock().await;
        let harness = harness(&base_url).await;
        let controller = ScriptedController::new(1, 1, 0);
        controller.enqueue(ControllerWorkCommand::Ping { at: Tick(4_242) });
        let source =
            crate::phase_integration::controller_credit_fixtures::position_addressed_multi_turn_source(1, 1, MODEL)
                .await;
        let workload = Rc::new(
            ControllerCreditWorkload::new(
                controller.clone(),
                source,
                harness.ledger.clone(),
                harness.clock.clone(),
                0,
            )
            .expect("source"),
        );

        let records = run_to_records(&harness, workload.clone()).await;

        assert_eq!(records.len(), 1, "the credit still executed");
        assert!(
            controller.events.borrow().iter().any(|event| matches!(
                event,
                WorkerCreditEvent::Pong {
                    ping_at: Tick(4_242)
                }
            )),
            "the ping was not answered"
        );
    });
}

/// How long the mock holds a request open in the cancellation tests. Far
/// longer than the run should take once the request is genuinely torn down,
/// so "cancelled" is measurable as elapsed wall time rather than asserted
/// from a status field alone.
const CANCEL_MOCK_DELAY: std::time::Duration = std::time::Duration::from_secs(30);

/// The run must finish inside this, which it can only do by abandoning the
/// in-flight request rather than waiting out [`CANCEL_MOCK_DELAY`].
const CANCEL_SETTLE_BUDGET: std::time::Duration = std::time::Duration::from_secs(10);

/// How long the mock holds a request open in the partial-cancel test.
///
/// That test asserts *which* credit is torn down, not how quickly the
/// teardown happened, so it has no use for [`CANCEL_MOCK_DELAY`]'s full
/// elapsed-time window — the unnamed credit is *supposed* to run to its
/// own terminal, and paying the whole window for it is dead wall time.
/// The hold still has to outlast the cancel's servicing: the cancel is
/// enqueued behind the two credits, so the workload picks it up within
/// microseconds of the named request going in flight. A whole second
/// clears that by six orders of magnitude and leaves the assertions
/// below untouched.
const PARTIAL_CANCEL_MOCK_DELAY: std::time::Duration = std::time::Duration::from_secs(1);

struct HeldFirstToken {
    inner: Rc<ScriptedController>,
    entered: Notify,
    released: Notify,
    admissions: Cell<usize>,
}

#[async_trait(?Send)]
impl CreditWorkSource for HeldFirstToken {
    fn enter_phase(&self, phase: u32) -> Result<()> {
        self.inner.enter_phase(phase)
    }

    async fn recv(&self) -> Result<Option<ControllerWorkCommand>> {
        self.inner.recv().await
    }

    async fn report(&self, event: WorkerCreditEvent) -> Result<()> {
        if matches!(event, WorkerCreditEvent::FirstToken { .. }) {
            self.admissions.set(self.admissions.get() + 1);
            self.entered.notify_one();
            self.released.notified().await;
        }
        self.inner.report(event).await
    }

    fn worker_slots(&self) -> u32 {
        1
    }
}

#[test]
fn a_full_first_token_window_keeps_its_future_and_services_named_cancel() {
    local(async {
        let base_url = crate::phase_integration::controller_credit_fixtures::spawn_delayed_mock(
            CANCEL_MOCK_DELAY,
        )
        .await;
        let harness = harness(&base_url).await;
        let controller = ScriptedController::new(1, 1, 0);
        let lane = Rc::new(HeldFirstToken {
            inner: controller.clone(),
            entered: Notify::new(),
            released: Notify::new(),
            admissions: Cell::new(0),
        });
        let source =
            crate::phase_integration::controller_credit_fixtures::position_addressed_multi_turn_source(1, 1, MODEL)
                .await;
        let workload = Rc::new(
            ControllerCreditWorkload::new(
                lane.clone(),
                source,
                harness.ledger.clone(),
                harness.clock.clone(),
                0,
            )
            .unwrap(),
        );
        tokio::time::timeout(CANCEL_SETTLE_BUDGET, async {
            tokio::join!(run_to_records(&harness, workload.clone()), async {
                while !workload.contains_credit_for_probe(CreditId(0)) {
                    tokio::task::yield_now().await;
                }
                workload.first_token_for_probe(CreditId(0), Tick(123));
                workload.signal_ready_for_probe();
                lane.entered.notified().await;
                controller.enqueue(ControllerWorkCommand::Cancel {
                    credits: vec![CreditId(0)],
                });
                while workload.has_credit_entry_for_probe(CreditId(0)) {
                    tokio::task::yield_now().await;
                }
                assert!(!workload.in_flight_is_empty_for_probe());
                assert_eq!(lane.admissions.get(), 1);
                lane.released.notify_one();
            });
        })
        .await
        .unwrap();
        assert_eq!(
            lane.admissions.get(),
            1,
            "the pending report future was replaced"
        );
        assert_eq!(
            controller.returns(),
            vec![(CreditId(0), CreditReturnKind::Cancelled)]
        );
        assert!(controller.events.borrow().iter().any(|event| matches!(
            event,
            WorkerCreditEvent::FirstToken {
                credit: CreditId(0),
                at: Tick(123)
            }
        )));
        assert!(workload.in_flight_is_empty_for_probe());
    });
}

/// **Cancellation's executed proof, ordinary dispatch path.**
///
/// The mock holds the request open for [`CANCEL_MOCK_DELAY`]; the
/// controller cancels the credit by name while it is in flight. The run
/// finishing inside [`CANCEL_SETTLE_BUDGET`] is the measurable part: an
/// accounted-but-not-enforced cancel would have let the request run to its
/// own terminal and taken the full delay.
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn a_named_cancel_tears_down_the_in_flight_request_instead_of_waiting_it_out() {
    local(async {
        let base_url = crate::phase_integration::controller_credit_fixtures::spawn_delayed_mock(
            CANCEL_MOCK_DELAY,
        )
        .await;
        let harness = harness(&base_url).await;
        let controller = ScriptedController::new(1, 1, 0);
        controller.enqueue(ControllerWorkCommand::Cancel {
            credits: vec![CreditId(0)],
        });
        let source =
            crate::phase_integration::controller_credit_fixtures::position_addressed_multi_turn_source(1, 1, MODEL)
                .await;
        let workload = Rc::new(
            ControllerCreditWorkload::new(
                controller.clone(),
                source,
                harness.ledger.clone(),
                harness.clock.clone(),
                0,
            )
            .expect("source"),
        );

        let started = std::time::Instant::now();
        let records = run_to_records(&harness, workload.clone()).await;
        let elapsed = started.elapsed();

        assert!(
            elapsed < CANCEL_SETTLE_BUDGET,
            "the cancel did not tear the request down: the run took {elapsed:?}, which means \
             it waited for the mock's own {CANCEL_MOCK_DELAY:?} terminal"
        );
        assert_eq!(
            controller.returns(),
            vec![(CreditId(0), CreditReturnKind::Cancelled)],
            "a torn-down request must settle its credit as cancelled"
        );
        assert_eq!(
            workload.outcome(),
            CreditConsumerOutcome {
                executed: 1,
                rejected: 0,
                cancelled: 1,
            },
        );
        // A request abandoned mid-flight never reaches the worker's
        // measurement terminal, so it contributes no captured record. That
        // is the point: the bytes it would have measured never arrived.
        assert!(
            records.is_empty(),
            "a torn-down request must not fabricate a completed record: {records:?}"
        );
    });
}

/// A cancel naming only SOME of the credits in flight is exact under
/// credit dispatch: the named credit's token rides with it to the worker
/// that owns it, which abandons only that request, while the unnamed
/// request keeps running and returns normally.
#[test]
fn a_partial_cancel_under_credit_dispatch_tears_down_only_the_named_request() {
    local(async {
        let base_url = crate::phase_integration::controller_credit_fixtures::spawn_delayed_mock(
            PARTIAL_CANCEL_MOCK_DELAY,
        )
        .await;
        let harness = harness_with_workers(&base_url, 2).await;
        let controller = ScriptedController::new(2, 1, 0);
        controller.enqueue(ControllerWorkCommand::Cancel {
            credits: vec![CreditId(0)],
        });
        let source =
            crate::phase_integration::controller_credit_fixtures::position_addressed_multi_turn_source(2, 1, MODEL)
                .await;
        let workload = Rc::new(
            ControllerCreditWorkload::new(
                controller.clone(),
                source,
                harness.ledger.clone(),
                harness.clock.clone(),
                0,
            )
            .expect("source"),
        );

        run_to_records_with_credit_dispatch(&harness, workload.clone()).await;

        let mut returns = controller.returns();
        returns.sort_by_key(|(credit, _)| credit.0);
        assert_eq!(
            returns,
            vec![
                (CreditId(0), CreditReturnKind::Cancelled),
                (CreditId(1), CreditReturnKind::Normal),
            ],
            "only the named credit is torn down"
        );
        assert_eq!(
            workload.outcome(),
            CreditConsumerOutcome {
                executed: 2,
                rejected: 0,
                cancelled: 1,
            },
        );
    });
}

/// A cancel covering everything the group holds IS applied under credit
/// dispatch — the shape `ControllerCreditRouter::cancel_all` actually
/// frames — and every credit comes back cancelled.
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn a_covering_cancel_under_credit_dispatch_abandons_every_in_flight_request() {
    local(async {
        let base_url = crate::phase_integration::controller_credit_fixtures::spawn_delayed_mock(
            CANCEL_MOCK_DELAY,
        )
        .await;
        let harness = harness_with_workers(&base_url, 2).await;
        let controller = ScriptedController::new(2, 1, 0);
        // Empty means "everything this group holds", the other shape the
        // command admits.
        controller.enqueue(ControllerWorkCommand::Cancel {
            credits: Vec::new(),
        });
        let source =
            crate::phase_integration::controller_credit_fixtures::position_addressed_multi_turn_source(2, 1, MODEL)
                .await;
        let workload = Rc::new(
            ControllerCreditWorkload::new(
                controller.clone(),
                source,
                harness.ledger.clone(),
                harness.clock.clone(),
                0,
            )
            .expect("source"),
        );

        let started = std::time::Instant::now();
        let records = run_to_records_with_credit_dispatch(&harness, workload.clone()).await;
        let elapsed = started.elapsed();

        assert!(
            elapsed < CANCEL_SETTLE_BUDGET,
            "the placement-wide cancel did not tear the requests down: the run took {elapsed:?}"
        );
        let returns = controller.returns();
        assert_eq!(returns.len(), 2);
        assert!(
            returns
                .iter()
                .all(|(_, kind)| *kind == CreditReturnKind::Cancelled),
            "every credit the cancel covered must settle as cancelled: {returns:?}"
        );
        // The worker's own drain still surfaces the abandoned requests, but
        // as unsuccessful ones — never as completed measurements. (They are
        // marked `errored` rather than `canceled`: the placement-wide latch
        // aborts the worker's dispatch, which is the pre-existing shape of
        // this path, shared with grace escalation.)
        assert!(
            records
                .iter()
                .all(|record| record.ingest.errored || record.ingest.canceled),
            "a torn-down request must not be recorded as a completed measurement: {records:?}"
        );
    });
}

/// **The heartbeat producer's executed proof.**
///
/// One credit, one request the mock holds open for far longer than the
/// heartbeat period, and no other lane traffic at all — the shape that
/// otherwise looks silent to the controller's liveness sweep. The driver
/// must emit repeated `Heartbeat`s for that credit *while it is still in
/// flight*, i.e. strictly before its `Return`.
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn a_long_running_request_keeps_proving_liveness_while_it_is_still_in_flight() {
    const REQUEST_DELAY: std::time::Duration = std::time::Duration::from_millis(600);
    const HEARTBEAT_INTERVAL_NS: i64 = 50_000_000;

    local(async {
        let base_url =
            crate::phase_integration::controller_credit_fixtures::spawn_delayed_mock(REQUEST_DELAY)
                .await;
        let harness = harness(&base_url).await;
        let controller = ScriptedController::new(1, 1, 0);
        let source =
            crate::phase_integration::controller_credit_fixtures::position_addressed_multi_turn_source(1, 1, MODEL)
                .await;
        let workload = Rc::new(
            ControllerCreditWorkload::new(
                controller.clone(),
                source,
                harness.ledger.clone(),
                harness.clock.clone(),
                0,
            )
            .expect("source")
            .with_heartbeat_interval_ns(HEARTBEAT_INTERVAL_NS),
        );

        let records = run_to_records(&harness, workload.clone()).await;
        assert_eq!(records.len(), 1, "the request still completed normally");

        let events = controller.events.borrow();
        let heartbeats_before_return = events
            .iter()
            .take_while(|event| !matches!(event, WorkerCreditEvent::Return { .. }))
            .filter(|event| matches!(event, WorkerCreditEvent::Heartbeat(CreditId(0))))
            .count();
        // 600 ms of request against a 50 ms period leaves ample margin for a
        // loaded CI box; the assertion is "repeatedly", not "exactly 12".
        assert!(
            heartbeats_before_return >= 3,
            "a group holding one long request must keep proving liveness, saw \
             {heartbeats_before_return} heartbeats in {events:?}"
        );
        // A heartbeat must never settle the credit: exactly one terminal.
        assert_eq!(
            controller.returns(),
            vec![(CreditId(0), CreditReturnKind::Normal)]
        );
    });
}

/// No credits for 800 seconds, with commands every second: neither empty
/// inventory nor traffic may suppress the free-running group heartbeat.
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn an_idle_driver_keeps_proving_liveness_despite_continuous_commands() {
    local(async {
        let base_url = crate::phase_integration::controller_credit_fixtures::spawn_mock().await;
        let harness = harness(&base_url).await;
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let controller = ScriptedController::new(0, 1, 0);
        let source =
            crate::phase_integration::controller_credit_fixtures::position_addressed_multi_turn_source(1, 1, MODEL)
                .await;
        let workload = Rc::new(
            ControllerCreditWorkload::new(
                controller.clone(),
                source,
                harness.ledger.clone(),
                clock.clone(),
                0,
            )
            .expect("source")
            .with_heartbeat_interval_ns(5_000_000_000),
        );
        let script = async {
            controller
                .wait_for_reports(|events| {
                    events
                        .iter()
                        .any(|event| matches!(event, WorkerCreditEvent::Dispatchable(true)))
                })
                .await;
            for second in 1..=800 {
                clock.advance_to(second * 1_000_000_000);
                controller.enqueue(ControllerWorkCommand::Ping {
                    at: Tick(second as u64),
                });
                controller
                    .wait_for_reports(|events| {
                        let answered = events.iter().any(|event| {
                            matches!(event,
                            WorkerCreditEvent::Pong { ping_at } if *ping_at == Tick(second as u64))
                        });
                        let heartbeats = events
                            .iter()
                            .filter(|event| matches!(event, WorkerCreditEvent::Dispatchable(true)))
                            .count();
                        answered && heartbeats == 1 + second as usize / 5
                    })
                    .await;
            }
            controller.enqueue(ControllerWorkCommand::Shutdown);
        };
        let records = tokio::select! {
            (records, ()) = async { tokio::join!(run_to_records(&harness, workload), script) } => records,
            () = harness.clock.clone().sleep(10_000_000_000) => panic!("idle heartbeat script did not finish"),
        };
        let heartbeats = controller
            .events
            .borrow()
            .iter()
            .filter(|event| matches!(event, WorkerCreditEvent::Dispatchable(true)))
            .count();
        assert_eq!(
            heartbeats, 161,
            "initial readiness plus 160 periodic heartbeats"
        );
        assert!(records.is_empty());
        assert!(
            controller.returns().is_empty(),
            "liveness never settles a credit"
        );
    });
}

/// **The `WorkerLost` producer's executed proof.**
///
/// A worker group that loses two of its own local execution threads reports
/// exactly two `WorkerLost` events — one per loss, never a repeat on every
/// subsequent tick — and keeps draining its lane afterwards.
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn each_lost_local_worker_is_reported_to_the_controller_exactly_once() {
    local(async {
        let base_url = crate::phase_integration::controller_credit_fixtures::spawn_mock().await;
        let harness = harness(&base_url).await;
        let dispatcher = Rc::new(LosingDispatcher {
            inner: harness.dispatcher.clone(),
            losses: Cell::new(0),
        });
        let controller = ScriptedController::new(0, 1, 0);
        let source =
            crate::phase_integration::controller_credit_fixtures::position_addressed_multi_turn_source(1, 1, MODEL)
                .await;
        let workload = Rc::new(
            ControllerCreditWorkload::new(
                controller.clone(),
                source,
                harness.ledger.clone(),
                harness.clock.clone(),
                0,
            )
            .expect("source")
            .with_heartbeat_interval_ns(10_000_000),
        );

        let placement = dispatcher.clone();
        let stopper = controller.clone();
        tokio::task::spawn_local(async move {
            tokio::time::sleep(std::time::Duration::from_millis(40)).await;
            placement.losses.set(2);
            // Several more ticks pass before the lane closes, which is what
            // makes "exactly two" a claim about deduplication rather than
            // about there being only one tick.
            tokio::time::sleep(std::time::Duration::from_millis(120)).await;
            stopper.enqueue(ControllerWorkCommand::Shutdown);
        });

        aiperf_engine::phase::phase_runtime::run_scheduled_workload(
            workload.clone(),
            harness.clock.clone(),
            harness.clock.now_ns(),
            dispatcher,
            StopConfig::default(),
            false,
        )
        .await
        .expect("the credit-driven phase completes");
        harness
            .reports
            .seal_reports()
            .await
            .expect("sealed reports");
        harness.backend.shutdown().await.expect("backend shutdown");

        let reported = controller
            .events
            .borrow()
            .iter()
            .filter(|event| matches!(event, WorkerCreditEvent::WorkerLost))
            .count();
        assert_eq!(
            reported,
            2,
            "one report per lost worker, and no repeats: {:?}",
            controller.events.borrow()
        );
        assert_eq!(workload.stop_reason(), Some(CreditConsumerStop::Shutdown));
    });
}

/// A work source whose reports park until the test opens the gate: the pin
/// for the driver's invariant that the command receive stays armed while a
/// report is in flight — a full event window must never block the command
/// drain (that drain is what releases the controller's command window).
struct GatedReportSource {
    commands: RefCell<std::collections::VecDeque<ControllerWorkCommand>>,
    wake: tokio::sync::Notify,
    report_open: Rc<Cell<bool>>,
    report_parked: Rc<tokio::sync::Notify>,
    report_release: Rc<tokio::sync::Notify>,
    delivered: Rc<Cell<usize>>,
    both_delivered: Rc<tokio::sync::Notify>,
}

impl GatedReportSource {
    fn new() -> Rc<Self> {
        Rc::new(Self {
            commands: RefCell::new(std::collections::VecDeque::new()),
            wake: tokio::sync::Notify::new(),
            report_open: Rc::new(Cell::new(false)),
            report_parked: Rc::new(tokio::sync::Notify::new()),
            report_release: Rc::new(tokio::sync::Notify::new()),
            delivered: Rc::new(Cell::new(0)),
            both_delivered: Rc::new(tokio::sync::Notify::new()),
        })
    }

    /// Deliver a command after the source is running: recv wakes and
    /// returns it on its next poll.
    fn enqueue(&self, command: ControllerWorkCommand) {
        self.commands.borrow_mut().push_back(command);
        self.wake.notify_one();
    }
}

#[async_trait(?Send)]
impl CreditWorkSource for GatedReportSource {
    async fn recv(&self) -> Result<Option<ControllerWorkCommand>> {
        loop {
            if let Some(command) = self.commands.borrow_mut().pop_front() {
                self.delivered.set(self.delivered.get() + 1);
                if self.delivered.get() == 2 {
                    self.both_delivered.notify_one();
                }
                return Ok(Some(command));
            }
            self.wake.notified().await;
        }
    }

    async fn report(&self, _event: WorkerCreditEvent) -> Result<()> {
        // Signal the park, then wait for the test to open the gate. The
        // parked signal and the release are separate notifies: a report
        // must never consume its own wake.
        self.report_parked.notify_one();
        while !self.report_open.get() {
            self.report_release.notified().await;
        }
        Ok(())
    }

    fn worker_slots(&self) -> u32 {
        1
    }
}

#[test]
fn command_receive_stays_armed_while_a_report_is_parked() {
    local(async {
        let base_url = crate::phase_integration::controller_credit_fixtures::spawn_mock().await;
        let source = GatedReportSource::new();
        let (report_open, report_parked, report_release, delivered, both_delivered) = (
            source.report_open.clone(),
            source.report_parked.clone(),
            source.report_release.clone(),
            source.delivered.clone(),
            source.both_delivered.clone(),
        );
        let harness = harness(&base_url).await;
        let workload = Rc::new(
            ControllerCreditWorkload::new(
                source.clone(),
                crate::phase_integration::controller_credit_fixtures::position_addressed_multi_turn_source(
                    1, 1, MODEL,
                )
                .await,
                harness.ledger.clone(),
                harness.clock.clone(),
                0,
            )
            .expect("a position-addressed source is accepted"),
        );
        let driver = tokio::task::spawn_local({
            let workload = workload.clone();
            async move { run_to_records(&harness, workload).await }
        });

        // The first report (the lane's Connected) parks on the gate. With
        // no commands queued yet, the driver is parked in its select.
        tokio::time::timeout(std::time::Duration::from_secs(5), report_parked.notified())
            .await
            .expect("the first report parks");
        // Only now deliver the commands: both must be received while the
        // report is still parked — the command drain never waits on it.
        source.enqueue(ControllerWorkCommand::Ping {
            at: aiperf_workloads::routing::ids::Tick(1),
        });
        source.enqueue(ControllerWorkCommand::Shutdown);
        tokio::time::timeout(std::time::Duration::from_secs(5), both_delivered.notified())
            .await
            .expect("both commands are received while the report is parked");
        assert_eq!(delivered.get(), 2);
        assert!(
            !report_open.get(),
            "the gate was never opened before this assertion"
        );

        // Release the reports; the run then drains and stops cleanly.
        report_open.set(true);
        report_release.notify_waiters();
        tokio::time::timeout(std::time::Duration::from_secs(30), driver)
            .await
            .expect("the driver finishes once reports flow")
            .expect("driver task");
        assert_eq!(workload.stop_reason(), Some(CreditConsumerStop::Shutdown));
    });
}
