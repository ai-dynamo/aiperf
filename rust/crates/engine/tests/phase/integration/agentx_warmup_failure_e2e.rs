// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Root-primer failures cross the real phased runner as errors, never profiling.
//!
//! This covers `run_scheduled_phases` and its normal runner/orchestrator cleanup.
//! The injected dispatcher returns `Ok(outcome)` for every failure: it neither
//! throws nor stops the run itself. Authored `OnFailure::Continue` parsing and
//! resolution live above this API (PhaseConfig has no request-failure policy);
//! this suite does not claim that separate CLI/configuration boundary is covered.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::cancellation::RunCancellation;
use aiperf_core::clock::drive_sim;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::endpoints::{EndpointRegistry, PreparedEndpointTable, RawEndpointConfig};
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnAccounting;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::registry::EndpointId;
use aiperf_core::request_execution::credit::{CreditCancellation, CreditResponses};
use aiperf_core::request_execution::dispatch::CreditReportOrigin;
use aiperf_core::segment_store::body_plan::RequestBody;
use aiperf_workloads::agentx::loader::{ReconstructedConversation, ReconstructedTurn};
use aiperf_workloads::agentx::synth::ChatMessage;
use aiperf_workloads::agentx::trajectory_snapshot::CanonicalTraceIndex;
use aiperf_workloads::multiturn::{
    ConversationSource, NativeDatasetConversationSource, PreparedEndpointTableResolver,
    prepare_resident_dataset,
};
use aiperf_workloads::scheduling::agentic_tree::{AgenticLanePlan, build_tree_specs};
use aiperf_workloads::scheduling::scheduled::{
    OperationDispatchFailure, ScheduledAncillaryPolicies, ScheduledRuntime, TurnCreditReport,
    TurnCreditReportKind, TurnCreditTransport, TurnDispatcher, Workload,
};
use aiperf_workloads::timing::scheduler::LocalTaskScheduler;
use aiperf_workloads::timing::{
    GracePeriod, PhaseBranchStats, PhaseConfig, PhaseKind, PhaseObserver, PhaseStats, StopConfig,
};
use async_trait::async_trait;
use {
    aiperf_workloads::phase_decision::agentic_replay::AgenticPhase,
    aiperf_workloads::phase_decision::agentic_replay::AgenticReplayConfig,
    aiperf_workloads::phase_decision::agentic_replay::AgenticReplayWorkload,
    aiperf_workloads::phase_decision::agentic_replay::new_warmup_handoff_carrier,
};
use {
    aiperf_workloads::scheduled_phase::runtime::ScheduledPhasePlan,
    aiperf_workloads::scheduled_phase::runtime::run_scheduled_phases_with_cancellation,
};

fn conversations() -> Vec<ReconstructedConversation> {
    vec![ReconstructedConversation {
        session_id: "root".into(),
        replay_scope_id: "root".into(),
        parent_conversation_id: None,
        turns: [0.0, 100.0, 200.0]
            .into_iter()
            .enumerate()
            .map(|(index, timestamp)| ReconstructedTurn {
                timestamp_ms: Some(timestamp),
                delay_ms: Some(90.0),
                api_time_ms: Some(10.0),
                source_trace_id: "root".into(),
                source_outer_idx: index as i64,
                source_inner_idx: None,
                source_kind: "weka_main".into(),
                model: "model".into(),
                max_tokens: 8,
                raw_messages: vec![ChatMessage::plain("user", format!("request-{index}"))],
                reset_context: false,
                theoretical_prefix_cache_hit_blocks: 0,
                theoretical_prefix_cache_total_blocks: 1,
                input_kind: None,
                spawn_branch: Vec::new(),
                join_prerequisite: Vec::new(),
            })
            .collect(),
    }]
}

fn source(conversations: &[ReconstructedConversation]) -> Box<dyn ConversationSource> {
    let dataset = aiperf_workloads::agentx::source_programs::compile_dataset(
        conversations,
        false,
        false,
        CacheBustTarget::None,
        aiperf_workloads::agentx::source_programs::SourceInputCounts::Client(&str::len),
    )
    .unwrap();
    let endpoint_id = EndpointId::new("chat").unwrap();
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(&endpoint_id, RawEndpointConfig::default())
        .unwrap();
    let mut table = PreparedEndpointTable::new();
    let key = table.push(endpoint).unwrap();
    let resolver = Rc::new(
        PreparedEndpointTableResolver::single(
            Rc::new(table),
            PreparedEndpointReference { key, endpoint_id },
        )
        .unwrap(),
    );
    let resident = prepare_resident_dataset(
        dataset,
        resolver.as_ref(),
        "model",
        &aiperf_workloads::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    Box::new(
        NativeDatasetConversationSource::sequential_with_prepared_resolver(
            aiperf_workloads::dataset::ResidentDatasetView::full(resident),
            "model",
            8,
            resolver,
        )
        .unwrap(),
    )
}

type ObservedRequests = Rc<RefCell<Vec<(usize, usize, TurnAccounting, usize)>>>;

struct NormalFailureDispatcher {
    clock: Rc<dyn Clock>,
    terminal: ReplayTerminalStatus,
    requests: ObservedRequests,
    closed: RefCell<Vec<String>>,
    credit: Option<RunCancelledPrimer>,
}

/// Hold the actual primer credit until the real run owner cancels its transport.
struct RunCancelledPrimer {
    cancellation: RunCancellation,
    clock: Rc<dyn Clock>,
    return_error: bool,
    requests: ObservedRequests,
    outstanding: Cell<Option<uuid::Uuid>>,
    returned: RefCell<Option<TurnCreditReport>>,
    ready: tokio::sync::Notify,
    discarded: RefCell<Vec<uuid::Uuid>>,
}

#[async_trait(?Send)]
impl TurnCreditTransport for RunCancelledPrimer {
    fn send_credit(
        &self,
        turn: TurnToSend,
        _cancellation: CreditCancellation,
        _responses: CreditResponses,
    ) -> anyhow::Result<()> {
        assert!(self.outstanding.replace(Some(turn.uuid)).is_none());
        self.requests.borrow_mut().push((
            turn.turn_index,
            turn.num_turns,
            turn.accounting,
            turn.max_output_tokens,
        ));
        self.cancellation.cancel();
        Ok(())
    }

    async fn next_credit_report(&self) -> Option<TurnCreditReport> {
        loop {
            let notified = self.ready.notified();
            if let Some(report) = self.returned.borrow_mut().take() {
                return Some(report);
            }
            notified.await;
        }
    }

    fn cancel_credits(&self) {
        if let Some(uuid) = self.outstanding.take() {
            let kind = if self.return_error {
                let error =
                    anyhow::anyhow!("execution command cancelled before response settlement")
                        .context(OperationDispatchFailure {
                            message: "execution command cancelled before response settlement"
                                .into(),
                            start_ns: self.clock.now_ns(),
                            end_ns: self.clock.now_ns(),
                            terminal: ReplayTerminalStatus::Canceled,
                            context_overflow: false,
                        });
                TurnCreditReportKind::CreditReturn(Box::new(Err(error)))
            } else {
                TurnCreditReportKind::Cancelled
            };
            *self.returned.borrow_mut() = Some(TurnCreditReport {
                uuid,
                kind,
                origin: CreditReportOrigin::Worker,
            });
            self.ready.notify_one();
        }
    }

    fn local_worker_losses(&self) -> u64 {
        0
    }
}

#[async_trait(?Send)]
impl TurnDispatcher for NormalFailureDispatcher {
    fn credit_transport(&self) -> Option<&dyn TurnCreditTransport> {
        self.credit
            .as_ref()
            .map(|credit| credit as &dyn TurnCreditTransport)
    }

    fn discard_turn(&self, uuid: uuid::Uuid) {
        if let Some(credit) = &self.credit {
            credit.discarded.borrow_mut().push(uuid);
        }
    }

    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        assert!(
            self.credit.is_none(),
            "run cancellation must exercise credit placement"
        );
        assert!(!turn.session.backend.is_owner_managed());
        assert!(matches!(
            turn.request_body.as_ref(),
            Some(RequestBody::Views(_))
        ));
        // The agentic warmup builds every primer under its one-token override
        // and records it, so the HTTP dispatch accepts a contentless reply.
        assert!(turn.asks_for_one_token());
        assert!(!turn.outside_slice);
        assert_eq!(turn.slice_lane, None);
        self.requests.borrow_mut().push((
            turn.turn_index,
            turn.num_turns,
            turn.accounting,
            turn.max_output_tokens,
        ));
        let start_ns = self.clock.now_ns();
        observer.on_admit(turn.uuid, start_ns, 0);
        self.clock.clone().sleep(10_000_000).await;
        on_first_token(10_000_000);
        observer.on_terminal(turn.uuid, self.terminal);
        Ok(TurnDispatchOutcome {
            completion_error: match self.terminal {
                ReplayTerminalStatus::Rejected | ReplayTerminalStatus::Failed => {
                    aiperf_core::model::exchange::measure::observe::CompletionError::Present
                }
                // Match grace cancellation: no measured error record exists.
                ReplayTerminalStatus::Completed | ReplayTerminalStatus::Canceled => {
                    aiperf_core::model::exchange::measure::observe::CompletionError::Absent
                }
            },
            start_ns,
            end_ns: self.clock.now_ns(),
            last_content_ns: None,
            terminal: self.terminal,
            response_text: String::new(),
            model_response: ModelResponseMetadata::default(),
            prompt_tokens: None,
            completion_tokens: Some(0),
            chat_capture: None,
            http: Default::default(),
        })
    }

    fn close_session(&self, id: &str) {
        self.closed.borrow_mut().push(id.to_owned());
    }
}

/// Observation only: the real workload still owns all scheduling and failures.
struct ObserveWorkload {
    inner: AgenticReplayWorkload,
    runtime: RefCell<Option<Rc<ScheduledRuntime>>>,
    executions: Cell<usize>,
}

#[async_trait(?Send)]
impl Workload for ObserveWorkload {
    fn name(&self) -> &'static str {
        "observed_agentic_replay"
    }

    async fn execute(&self, runtime: Rc<ScheduledRuntime>) -> anyhow::Result<()> {
        self.executions.set(self.executions.get() + 1);
        *self.runtime.borrow_mut() = Some(runtime.clone());
        self.inner.execute(runtime).await
    }
}

#[derive(Default)]
struct PhaseObservations {
    starts: RefCell<Vec<String>>,
    completed: RefCell<Vec<PhaseStats>>,
}

impl PhaseObserver for PhaseObservations {
    fn on_phase_start(&self, config: &PhaseConfig, _: PhaseStats) {
        self.starts.borrow_mut().push(config.id.clone());
    }
    fn on_progress(&self, _: PhaseStats) {}
    fn on_sending_complete(&self, _: PhaseStats) {}
    fn on_phase_complete(&self, stats: PhaseStats, _: Option<PhaseBranchStats>) {
        self.completed.borrow_mut().push(stats);
    }
}

fn assert_root_failure_stops_profile(
    terminal: ReplayTerminalStatus,
    cancel_run: bool,
    return_credit_error: bool,
) {
    let conversations = conversations();
    let trees = Rc::new(build_tree_specs(&conversations).unwrap());
    let snapshot = CanonicalTraceIndex::build(&conversations)
        .unwrap()
        .snapshot_at("root", 50.0)
        .unwrap()
        .unwrap();
    assert_eq!(snapshot.members.len(), 1);
    assert_eq!(snapshot.members[0].next_turn_index, 1);
    let lanes = Arc::new(AgenticLanePlan {
        lanes: vec![snapshot],
        recycle_roots: vec!["root".into()],
        sampler_draws: 1,
        loop_layout: None,
    });
    let carrier = new_warmup_handoff_carrier();
    let config = |phase| AgenticReplayConfig {
        phase,
        system_idle_gap_cap_ms: None,
        burst_phase_starts: false,
        benchmark_id: "root-primer-failure".into(),
        cache_bust_target: CacheBustTarget::None,
        trees: trees.clone(),
        concurrency: 1,
        lanes: lanes.clone(),
        cache_warmup_duration_s: None,
        warmup_requests_per_lane: (phase == AgenticPhase::Warmup).then_some(4),
        max_tokens_override: (phase == AgenticPhase::Warmup).then_some(1),
        warmup_handoff: carrier.clone(),
        root_idle_gap_cap_seconds: None,
    };
    let warmup = Rc::new(ObserveWorkload {
        inner: AgenticReplayWorkload::new(source(&conversations), config(AgenticPhase::Warmup))
            .unwrap(),
        runtime: RefCell::new(None),
        executions: Cell::new(0),
    });
    let profile = Rc::new(ObserveWorkload {
        inner: AgenticReplayWorkload::new(source(&conversations), config(AgenticPhase::Profiling))
            .unwrap(),
        runtime: RefCell::new(None),
        executions: Cell::new(0),
    });
    let phase_config = |name, kind| {
        PhaseConfig::new(
            name,
            kind,
            StopConfig {
                expected_num_sessions: Some(1),
                ..Default::default()
            },
        )
        .with_grace_period(GracePeriod::Infinite)
        .with_runtime_intervals(1_000_000, 1_000_000)
    };
    let plans = vec![
        ScheduledPhasePlan::new(
            phase_config("warmup", PhaseKind::Warmup),
            warmup.clone(),
            ScheduledAncillaryPolicies::default(),
        )
        .with_credit_dispatch(cancel_run),
        ScheduledPhasePlan::new(
            phase_config("profiling", PhaseKind::Profiling),
            profile.clone(),
            ScheduledAncillaryPolicies::default(),
        )
        .with_credit_dispatch(cancel_run),
    ];
    let clock = Rc::new(SimClock::new());
    let cancellation = cancel_run.then(RunCancellation::new);
    let requests = Rc::new(RefCell::new(Vec::new()));
    let credit = cancellation.clone().map(|cancellation| RunCancelledPrimer {
        cancellation,
        clock: clock.clone(),
        return_error: return_credit_error,
        requests: requests.clone(),
        outstanding: Cell::new(None),
        returned: RefCell::new(None),
        ready: tokio::sync::Notify::new(),
        discarded: RefCell::new(Vec::new()),
    });
    let dispatcher = Rc::new(NormalFailureDispatcher {
        clock: clock.clone(),
        terminal,
        requests,
        closed: RefCell::new(Vec::new()),
        credit,
    });
    let observer = Rc::new(PhaseObservations::default());
    let result_slot = Rc::new(RefCell::new(None));
    let result_out = result_slot.clone();
    let clock_for_run = clock.clone();
    let dispatcher_for_run = dispatcher.clone();
    let observer_for_run = observer.clone();
    let outcome = drive_sim(clock, move |_| async move {
        *result_out.borrow_mut() = Some(
            run_scheduled_phases_with_cancellation(
                plans,
                clock_for_run,
                dispatcher_for_run,
                observer_for_run,
                aiperf_results::metrics::native_report_observer_factory(),
                cancellation,
                None,
            )
            .await,
        );
    });
    assert!(
        !outcome.deadlocked,
        "failure cleanup must not hang the phase runner"
    );
    let result = result_slot.borrow_mut().take().unwrap();
    if cancel_run {
        let report = result.expect("run cancellation must retain the cancelled phase report");
        assert!(report.phases.iter().any(|phase| phase.was_cancelled));
        assert_eq!(
            dispatcher.credit.as_ref().unwrap().discarded.borrow().len(),
            1
        );
    } else {
        let error =
            result.expect_err("root primer failure must cross the real orchestrator boundary");
        assert!(
            format!("{error:#}").contains("agentic warmup root turn 0 failed"),
            "{error:#}"
        );
        // A real root failure still names its conversation and error detail.
        assert!(format!("{error:#}").contains("(conversation "), "{error:#}");
    }
    assert_eq!(warmup.executions.get(), 1);
    assert_eq!(
        profile.executions.get(),
        0,
        "profiling schedule must never execute"
    );
    assert!(profile.runtime.borrow().is_none());
    assert_eq!(&*observer.starts.borrow(), &["warmup"]);
    assert_eq!(
        &*dispatcher.requests.borrow(),
        &[(0, 3, TurnAccounting::OwnedRoot, 1)],
        "only original nonfinal primer0 may reach dispatch; no pressure/profile request"
    );
    assert!(
        carrier.lock().unwrap().is_none(),
        "failed warmup must not publish a reusable handoff"
    );
    let runtime = warmup.runtime.borrow().as_ref().unwrap().clone();
    if cancel_run {
        assert!(runtime.is_run_cancelled());
    }
    assert_eq!(runtime.active_session_count(), 0);
    assert_eq!(runtime.active_url_index_count(), 0);
    assert_eq!(runtime.session_retire_errors(), 0);
    assert!(
        runtime.is_sending_complete(),
        "session-count completion requires the tree owner to retire"
    );
    assert_eq!(
        runtime.scheduler().task_count(),
        0,
        "dispatch/deadline tasks must drain"
    );
    assert_eq!(dispatcher.closed.borrow().len(), 1);
    let completed = observer.completed.borrow();
    assert_eq!(completed.len(), 1, "only failed warmup has terminal stats");
    assert_eq!(completed[0].sent_sessions, 1);
    assert_eq!(completed[0].requests_sent, 1);
    if cancel_run {
        assert_eq!(completed[0].requests_cancelled, 1);
        assert!(completed[0].was_cancelled);
    }
    assert_eq!(completed[0].in_flight_requests, 0);
    assert_eq!(completed[0].in_flight_sessions, 0);
    assert_eq!(completed[0].pending_branch_work, 0);
}

#[test]
fn failed_nonfinal_root_primer_aborts_before_profile() {
    assert_root_failure_stops_profile(ReplayTerminalStatus::Failed, false, false);
}

#[test]
fn canceled_nonfinal_root_primer_aborts_before_profile() {
    assert_root_failure_stops_profile(ReplayTerminalStatus::Canceled, false, false);
}

#[test]
fn rejected_nonfinal_root_primer_aborts_before_profile() {
    assert_root_failure_stops_profile(ReplayTerminalStatus::Rejected, false, false);
}

#[test]
fn run_cancelled_nonfinal_root_primer_retains_cancelled_report() {
    assert_root_failure_stops_profile(ReplayTerminalStatus::Canceled, true, false);
}

#[test]
fn run_cancelled_primer_credit_error_retains_cancelled_report() {
    assert_root_failure_stops_profile(ReplayTerminalStatus::Canceled, true, true);
}
