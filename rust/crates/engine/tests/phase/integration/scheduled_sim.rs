// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic end-to-end schedule-policy tests over the real workload runtime.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::RequestTrace;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_workloads::multiturn::ConversationSource;
use aiperf_workloads::scheduling::fixed_schedule::{
    DatasetFixedScheduleSource, FixedScheduleConfig, FixedScheduleWorkload,
};
use aiperf_workloads::scheduling::scheduled::{
    ScheduledAncillaryPolicies, ScheduledRunReport, TurnDispatcher, Workload,
};
use aiperf_workloads::scheduling::user_centric::UserTargetController;
use aiperf_workloads::scheduling::user_centric::{UserCentricConfig, UserCentricWorkload};
use aiperf_workloads::timing::{BernoulliFixedDelay, Phase, RoundRobinUrlSelector, StopConfig};
use async_trait::async_trait;
use {
    aiperf_engine::phase::phase_runtime::run_scheduled_workload,
    aiperf_engine::phase::phase_runtime::run_scheduled_workload_with_ancillary,
};

use crate::phase_integration::common;

/// Block on an async conversation-source builder from a throwaway current-thread
/// runtime, so the sync `#[test]` bodies can construct sources before entering
/// `drive_sim`/`run_sim` (never nest `block_on` inside those closures).
fn block_on_source<F>(fut: F) -> Box<dyn ConversationSource>
where
    F: std::future::Future<Output = Box<dyn ConversationSource>>,
{
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(fut)
}

#[derive(Clone, Debug)]
struct SeenTurn {
    conversation_id: String,
    turn_index: usize,
    roles: Vec<String>,
    cancel_after_ns: Option<i64>,
    url_index: Option<u32>,
}

struct SimDispatcher {
    clock: Rc<dyn Clock>,
    origin_ns: i64,
    ttft_ns: i64,
    itl_ns: i64,
    active: Cell<usize>,
    max_active: Cell<usize>,
    seen: RefCell<Vec<SeenTurn>>,
    emit_first_token: bool,
}

type SeenCreditUrls = Rc<RefCell<Vec<(usize, Option<u32>)>>>;

struct CreditInspectWorkload {
    source: Rc<RefCell<Box<dyn ConversationSource>>>,
    first: TurnToSend,
    seen: SeenCreditUrls,
}

#[async_trait(?Send)]
impl Workload for CreditInspectWorkload {
    fn name(&self) -> &'static str {
        "credit_inspection"
    }

    async fn execute(
        &self,
        runtime: Rc<aiperf_workloads::scheduling::scheduled::ScheduledRuntime>,
    ) -> anyhow::Result<()> {
        issue_inspection_turn(
            runtime,
            self.source.clone(),
            self.first.clone(),
            self.seen.clone(),
        );
        Ok(())
    }
}

fn issue_inspection_turn(
    runtime: Rc<aiperf_workloads::scheduling::scheduled::ScheduledRuntime>,
    source: Rc<RefCell<Box<dyn ConversationSource>>>,
    turn: TurnToSend,
    seen: SeenCreditUrls,
) {
    let scheduled_ns = runtime.now_ns();
    let runtime_for_completion = runtime.clone();
    runtime.issue_turn(
        turn,
        scheduled_ns,
        None,
        Box::new(move |credit, outcome| {
            Box::pin(async move {
                seen.borrow_mut()
                    .push((credit.turn_index, credit.url_index));
                let capture = source
                    .borrow()
                    .prepare_reply_capture(credit, outcome.to_turn_response());
                let response = capture.await.unwrap();
                let next = source
                    .borrow()
                    .next_turn_by_id(
                        credit,
                        response,
                        aiperf_core::dispatch::turn::TurnBuildOptions {
                            phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                if let Some(next) = next {
                    issue_inspection_turn(runtime_for_completion, source, next, seen);
                }
            })
        }),
    );
}

impl SimDispatcher {
    fn new(clock: Rc<dyn Clock>, ttft_ns: i64, itl_ns: i64) -> Rc<Self> {
        Rc::new(Self {
            origin_ns: clock.now_ns(),
            clock,
            ttft_ns,
            itl_ns,
            active: Cell::new(0),
            max_active: Cell::new(0),
            seen: RefCell::new(Vec::new()),
            emit_first_token: true,
        })
    }

    /// Same simulated latency shape, but the response never produces a
    /// first-token event: only the terminal fires, which is how an empty
    /// response, an error, or a cancellation presents to a prefill holder.
    fn without_first_token(clock: Rc<dyn Clock>, ttft_ns: i64, itl_ns: i64) -> Rc<Self> {
        Rc::new(Self {
            origin_ns: clock.now_ns(),
            clock,
            ttft_ns,
            itl_ns,
            active: Cell::new(0),
            max_active: Cell::new(0),
            seen: RefCell::new(Vec::new()),
            emit_first_token: false,
        })
    }
}

#[async_trait(?Send)]
impl TurnDispatcher for SimDispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        // Prepare the fixture's reply count before simulated dispatch. A live
        // sink supplies this count too; waiting for real pool threads while
        // driving SimClock would advance virtual time for unrelated CPU work.
        let response_text = format!("reply-{}", turn.turn_index);
        let client_output_tokens = aiperf_core::model::exchange::TextTokenizer::count(
            &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
            &response_text,
        )?;
        let start_ns = self.clock.now_ns();
        let active = self.active.get() + 1;
        self.active.set(active);
        self.max_active.set(self.max_active.get().max(active));
        self.seen.borrow_mut().push(SeenTurn {
            conversation_id: turn.conversation_id.clone(),
            turn_index: turn.turn_index,
            roles: turn
                .request_body
                .as_ref()
                .and_then(|body| body.to_wire().ok())
                .and_then(|body| serde_json::from_slice::<serde_json::Value>(&body).ok())
                .and_then(|body| {
                    body.get("messages").and_then(|messages| {
                        messages.as_array().map(|messages| {
                            messages
                                .iter()
                                .filter_map(|message| {
                                    message
                                        .get("role")
                                        .and_then(|role| role.as_str())
                                        .map(String::from)
                                })
                                .collect::<Vec<_>>()
                        })
                    })
                })
                .unwrap_or_default(),
            cancel_after_ns: turn.cancel_after_ns,
            url_index: turn.url_index,
        });
        observer.on_admit(turn.uuid, start_ns - self.origin_ns, 0);

        self.clock.clone().sleep(self.ttft_ns).await;
        if self.emit_first_token {
            on_first_token(self.ttft_ns);
            observer.on_token(turn.uuid, self.clock.now_ns() - self.origin_ns);
        }
        for _ in 1..turn.max_output_tokens {
            self.clock.clone().sleep(self.itl_ns).await;
            observer.on_token(turn.uuid, self.clock.now_ns() - self.origin_ns);
        }
        observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
        let end_ns = self.clock.now_ns();
        self.active.set(self.active.get() - 1);
        Ok(TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            chat_capture: None,
            start_ns,
            end_ns,
            // This simulated dispatcher has no transport frames: the
            // completion event at `end_ns` is the only content signal.
            last_content_ns: Some(end_ns),
            terminal: ReplayTerminalStatus::Completed,
            response_text: response_text.clone(),
            model_response: ModelResponseMetadata {
                content: Some(response_text),
                client_output_tokens: Some(client_output_tokens),
                ..Default::default()
            },
            prompt_tokens: None,
            completion_tokens: None,
            http: RequestTrace::default(),
        })
    }
}

fn run_sim(
    clock: Rc<SimClock>,
    workload: Rc<dyn Workload>,
    dispatcher: Rc<dyn TurnDispatcher>,
    stop: aiperf_workloads::timing::StopConfig,
    enforce_stop: bool,
) -> ScheduledRunReport {
    let report = Rc::new(RefCell::new(None));
    let output = report.clone();
    let clock_for_body = clock.clone();
    let outcome = drive_sim(clock, move |_handle| async move {
        let clock_dyn: Rc<dyn Clock> = clock_for_body;
        let result = run_scheduled_workload(workload, clock_dyn, 0, dispatcher, stop, enforce_stop)
            .await
            .unwrap();
        *output.borrow_mut() = Some(result);
    });
    assert!(!outcome.deadlocked, "scheduled workload must drain");
    Rc::try_unwrap(report).ok().unwrap().into_inner().unwrap()
}

fn run_sim_with_policies(
    clock: Rc<SimClock>,
    workload: Rc<dyn Workload>,
    dispatcher: Rc<dyn TurnDispatcher>,
    stop: StopConfig,
    enforce_stop: bool,
    policies: ScheduledAncillaryPolicies,
) -> ScheduledRunReport {
    let report = Rc::new(RefCell::new(None));
    let output = report.clone();
    let clock_for_body = clock.clone();
    let outcome = drive_sim(clock, move |_handle| async move {
        let clock_dyn: Rc<dyn Clock> = clock_for_body;
        let result = run_scheduled_workload_with_ancillary(
            workload,
            clock_dyn,
            0,
            dispatcher,
            stop,
            enforce_stop,
            policies,
        )
        .await
        .unwrap();
        *output.borrow_mut() = Some(result);
    });
    assert!(!outcome.deadlocked, "scheduled workload must drain");
    Rc::try_unwrap(report).ok().unwrap().into_inner().unwrap()
}

#[test]
fn fixed_schedule_replays_absolute_relative_and_immediate_turns_exactly() {
    let source: Box<dyn ConversationSource> =
        block_on_source(common::prepared_source_from_conversations(
            serde_json::json!([
                {"session_id":"a","turns":[
                  {"timestamp":1000,"text":"a0","output_length":2},
                  {"timestamp":1120,"text":"a1","output_length":2},
                  {"delay":40,"text":"a2","output_length":2}
                ]},
                {"session_id":"b","turns":[
                  {"timestamp":1050,"text":"b0","output_length":2},
                  {"delay":25,"text":"b1","output_length":2},
                  {"text":"b2","output_length":2}
                ]}
            ]),
            "model",
            2,
        ));
    let schedule_source = Rc::new(
        DatasetFixedScheduleSource::new(FixedScheduleConfig {
            auto_offset_timestamps: true,
            start_offset_ms: None,
        })
        .unwrap(),
    );
    let workload: Rc<dyn Workload> = Rc::new(
        FixedScheduleWorkload::new(
            source,
            schedule_source,
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        )
        .unwrap(),
    );
    let clock = Rc::new(SimClock::new());
    let clock_dyn: Rc<dyn Clock> = clock.clone();
    let dispatcher = SimDispatcher::new(clock_dyn, 10_000_000, 5_000_000);
    let report = run_sim(
        clock,
        workload,
        dispatcher.clone(),
        aiperf_workloads::timing::StopConfig::default(),
        false,
    );

    assert_eq!(report.performance.request_counts.num_requests, 6);
    assert_eq!(report.performance.request_counts.completed_requests, 6);
    assert_eq!(report.performance.request_counts.total_output_tokens, 12);
    assert_eq!(
        report
            .native_metrics
            .finite_value(aiperf_core::model::report::metric_tag::MetricTagId::RequestCount),
        Some(6.0)
    );
    // EffectiveConcurrency is a sweep curve (Producer::SweepLine), not a
    // per-record distribution -- `MetricResult::distribution()`
    // returns `None` for it by design. `finite_value` reads the curve's avg.
    assert!(
        report
            .native_metrics
            .finite_value(aiperf_core::model::report::metric_tag::MetricTagId::EffectiveConcurrency)
            .is_some()
    );
    assert!(
        report
            .native_metrics
            .result(aiperf_core::model::report::metric_tag::MetricTagId::CreditDropLatency)
            .is_some(),
        "fixed schedules route turn_index==0 dispatch through the same worker-local \
         admit hop as every other workload (Python's FixedScheduleStrategy issues \
         Credit messages through the same CreditIssuer/drop_perf_ns path), so \
         session-first turns carry a credit-drop latency same as any other policy"
    );
    assert!(
        report
            .native_metrics
            .result(aiperf_core::model::report::metric_tag::MetricTagId::CreditToStartLatency)
            .is_some(),
        "fixed schedules stamp credit_issued_ns like the oracle, which issues every \
         entry through issue_credit"
    );
    assert!(
        report
            .native_metrics
            .result(aiperf_core::model::report::metric_tag::MetricTagId::EffectiveLatency)
            .is_some(),
        "the stamped credit-issue time yields credit-relative effective latency"
    );
    assert_eq!(report.schedule_timing.early_turns, 0);
    assert_eq!(report.schedule_timing.max_issue_lateness_ms, 0.0);
    assert_eq!(report.schedule_timing.mean_ttft_ms, Some(10.0));

    let offsets = |conversation_id: &str| {
        report
            .turns
            .iter()
            .filter(|record| record.conversation_id.as_deref() == Some(conversation_id))
            .map(|record| record.issued_offset_ns / 1_000_000)
            .collect::<Vec<_>>()
    };
    assert_eq!(offsets("a"), vec![0, 120, 175]);
    assert_eq!(offsets("b"), vec![50, 90, 105]);

    let seen = dispatcher.seen.borrow();
    let a2 = seen
        .iter()
        .find(|turn| turn.conversation_id == "a" && turn.turn_index == 2)
        .unwrap();
    assert_eq!(
        a2.roles,
        vec!["user", "assistant", "user", "assistant", "user"]
    );
}

/// Conversation source whose continuation metadata lookup fails the way a
/// corrupt trace does in the oracle (`get_next_turn_metadata` raises
/// `ValueError`; pinned ai-dynamo/aiperf @ 62510dc2b).
struct FailingContinuationSource {
    inner: Box<dyn ConversationSource>,
}

impl ConversationSource for FailingContinuationSource {
    fn conversations(
        &self,
    ) -> Box<
        dyn ExactSizeIterator<Item = &aiperf_workloads::dataset::model::ConversationMetadata> + '_,
    > {
        self.inner.conversations()
    }

    fn next(
        &mut self,
        x_correlation_id: Option<String>,
    ) -> anyhow::Result<aiperf_core::dispatch::turn::SampledSession> {
        self.inner.next(x_correlation_id)
    }

    fn session_for(
        &self,
        conversation_id: &str,
        x_correlation_id: String,
    ) -> anyhow::Result<aiperf_core::dispatch::turn::SampledSession> {
        self.inner.session_for(conversation_id, x_correlation_id)
    }

    fn next_turn_metadata_by_id(
        &self,
        credit: &aiperf_core::model::exchange::credit::IssuedCredit,
    ) -> anyhow::Result<aiperf_core::dispatch::turn::TurnMetadata> {
        Err(anyhow::anyhow!(
            "no turn {} in conversation {} (only 1 turns exist)",
            credit.turn_index + 1,
            credit.conversation_id
        ))
    }
}

/// A continuation that cannot be resolved is fatal to the phase, matching the
/// oracle's raise out of its credit-return callback: the run fails with the
/// root cause instead of warn-and-dropping the conversation's remaining turns.
#[test]
fn fixed_schedule_continuation_metadata_failure_fails_the_run() {
    let source: Box<dyn ConversationSource> = Box::new(FailingContinuationSource {
        inner: block_on_source(common::prepared_source_from_conversations(
            serde_json::json!([{"session_id":"a","turns":[
              {"timestamp":1000,"text":"a0","output_length":2},
              {"timestamp":1010,"text":"a1","output_length":2}
            ]}]),
            "model",
            2,
        )),
    });
    let schedule_source = Rc::new(
        DatasetFixedScheduleSource::new(FixedScheduleConfig {
            auto_offset_timestamps: true,
            start_offset_ms: None,
        })
        .unwrap(),
    );
    let workload: Rc<dyn Workload> = Rc::new(
        FixedScheduleWorkload::new(
            source,
            schedule_source,
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        )
        .unwrap(),
    );
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), 10_000_000, 5_000_000);
    let captured = Rc::new(RefCell::new(None));
    let output = captured.clone();
    let clock_for_body = clock.clone();
    let outcome = drive_sim(clock, move |_handle| async move {
        let clock_dyn: Rc<dyn Clock> = clock_for_body;
        let result = run_scheduled_workload(
            workload,
            clock_dyn,
            0,
            dispatcher,
            aiperf_workloads::timing::StopConfig::default(),
            false,
        )
        .await;
        *output.borrow_mut() = Some(result);
    });
    assert!(!outcome.deadlocked, "scheduled workload must drain");
    let result = Rc::try_unwrap(captured).ok().unwrap().into_inner().unwrap();
    let message = format!(
        "{:#}",
        result.expect_err("a failed continuation must fail the run")
    );
    assert!(
        message.contains("fixed-schedule continuation metadata failed for conversation a"),
        "error must name the failing conversation: {message}"
    );
    assert!(
        message.contains("no turn 1 in conversation a (only 1 turns exist)"),
        "error must carry the specific cause: {message}"
    );
}

/// Conversation source that fails continuation metadata for one conversation
/// only, leaving a healthy conversation's in-flight turn to settle after the
/// fatal latch lands.
struct SelectiveFailingSource {
    inner: Box<dyn ConversationSource>,
    failing_conversation_id: String,
}

impl ConversationSource for SelectiveFailingSource {
    fn conversations(
        &self,
    ) -> Box<
        dyn ExactSizeIterator<Item = &aiperf_workloads::dataset::model::ConversationMetadata> + '_,
    > {
        self.inner.conversations()
    }

    fn next(
        &mut self,
        x_correlation_id: Option<String>,
    ) -> anyhow::Result<aiperf_core::dispatch::turn::SampledSession> {
        self.inner.next(x_correlation_id)
    }

    fn session_for(
        &self,
        conversation_id: &str,
        x_correlation_id: String,
    ) -> anyhow::Result<aiperf_core::dispatch::turn::SampledSession> {
        self.inner.session_for(conversation_id, x_correlation_id)
    }

    fn next_turn_metadata_by_id(
        &self,
        credit: &aiperf_core::model::exchange::credit::IssuedCredit,
    ) -> anyhow::Result<aiperf_core::dispatch::turn::TurnMetadata> {
        if credit.conversation_id == self.failing_conversation_id {
            return Err(anyhow::anyhow!(
                "no turn {} in conversation {} (only 1 turns exist)",
                credit.turn_index + 1,
                credit.conversation_id
            ));
        }
        self.inner.next_turn_metadata_by_id(credit)
    }
}

/// A latched fatal error stops chained issuance for every conversation, not
/// just the failing one: `cancel_pending` clears only the work pending at
/// record time, so the continuation re-checks the latch before scheduling the
/// next turn. The healthy conversation's in-flight turn settles but issues
/// nothing further.
#[test]
fn fixed_schedule_fatal_latch_stops_chained_issuance_for_healthy_conversations() {
    let source: Box<dyn ConversationSource> = Box::new(SelectiveFailingSource {
        // "bad" turn 0 (output_length 1) completes at ttft = 10ms and its
        // continuation metadata lookup fails; "good" turn 0 (output_length 2)
        // completes at ttft+itl = 15ms, after the latch has landed.
        inner: block_on_source(common::prepared_source_from_conversations(
            serde_json::json!([
              {"session_id":"bad","turns":[
                {"timestamp":0,"text":"b0","output_length":1},
                {"timestamp":1000,"text":"b1","output_length":1}
              ]},
              {"session_id":"good","turns":[
                {"timestamp":0,"text":"g0","output_length":2},
                {"timestamp":100,"text":"g1","output_length":1},
                {"timestamp":200,"text":"g2","output_length":1}
              ]}
            ]),
            "model",
            2,
        )),
        failing_conversation_id: "bad".to_string(),
    });
    let schedule_source = Rc::new(
        DatasetFixedScheduleSource::new(FixedScheduleConfig {
            auto_offset_timestamps: true,
            start_offset_ms: None,
        })
        .unwrap(),
    );
    let workload: Rc<dyn Workload> = Rc::new(
        FixedScheduleWorkload::new(
            source,
            schedule_source,
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        )
        .unwrap(),
    );
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), 10_000_000, 5_000_000);
    let dispatcher_for_run = dispatcher.clone();
    let captured = Rc::new(RefCell::new(None));
    let output = captured.clone();
    let clock_for_body = clock.clone();
    let outcome = drive_sim(clock, move |_handle| async move {
        let clock_dyn: Rc<dyn Clock> = clock_for_body;
        let result = run_scheduled_workload(
            workload,
            clock_dyn,
            0,
            dispatcher_for_run,
            aiperf_workloads::timing::StopConfig::default(),
            false,
        )
        .await;
        *output.borrow_mut() = Some(result);
    });
    assert!(!outcome.deadlocked, "scheduled workload must drain");
    let result = Rc::try_unwrap(captured).ok().unwrap().into_inner().unwrap();
    let message = format!(
        "{:#}",
        result.expect_err("a failed continuation must fail the run")
    );
    assert!(
        message.contains("fixed-schedule continuation metadata failed for conversation bad turn 1"),
        "error must name the failing conversation and turn: {message}"
    );

    let seen = dispatcher.seen.borrow();
    let issued = |conversation_id: &str| {
        seen.iter()
            .filter(|turn| turn.conversation_id == conversation_id)
            .map(|turn| turn.turn_index)
            .collect::<Vec<_>>()
    };
    assert_eq!(issued("bad"), vec![0]);
    assert_eq!(
        issued("good"),
        vec![0],
        "a healthy conversation in flight at latch time must settle without \
         issuing its remaining chain"
    );
}

#[test]
fn ancillary_policies_cancel_each_selected_turn_and_pin_urls_per_session() {
    let source = block_on_source(common::prepared_source_from_conversations(
        serde_json::json!([
            {"session_id":"a","turns":[
              {"timestamp":0,"text":"hi","output_length":1},
              {"delay":1,"text":"hi","output_length":1},
              {"delay":1,"text":"hi","output_length":1}
            ]},
            {"session_id":"b","turns":[
              {"timestamp":0,"text":"hi","output_length":1},
              {"delay":1,"text":"hi","output_length":1},
              {"delay":1,"text":"hi","output_length":1}
            ]}
        ]),
        "model",
        1,
    ));
    let workload: Rc<dyn Workload> = Rc::new(
        FixedScheduleWorkload::new(
            source,
            Rc::new(
                DatasetFixedScheduleSource::new(FixedScheduleConfig {
                    auto_offset_timestamps: true,
                    start_offset_ms: None,
                })
                .unwrap(),
            ),
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        )
        .unwrap(),
    );
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), 1, 0);
    let cancellation = BernoulliFixedDelay::from_delay_ns_seed(Some(100.0), 123, Some(9)).unwrap();
    let selector = RoundRobinUrlSelector::new(vec!["http://a".into(), "http://b".into()]).unwrap();

    let report = run_sim_with_policies(
        clock,
        workload,
        dispatcher.clone(),
        StopConfig::default(),
        false,
        ScheduledAncillaryPolicies {
            cancellation_policy: Some(Box::new(cancellation)),
            url_selector: Some(Box::new(selector)),
            phase: Phase::Profiling,
        },
    );
    assert_eq!(report.turns.len(), 6);
    let seen = dispatcher.seen.borrow();
    assert!(seen.iter().all(|turn| turn.cancel_after_ns == Some(123)));
    for (conversation, expected_index) in [("a", 0), ("b", 1)] {
        let turns = seen
            .iter()
            .filter(|turn| turn.conversation_id == conversation)
            .collect::<Vec<_>>();
        assert_eq!(turns.len(), 3);
        assert_eq!(turns[0].turn_index, 0);
        assert!(
            turns
                .iter()
                .all(|turn| turn.url_index == Some(expected_index)),
            "all turns in session {conversation} must stay on endpoint {expected_index}"
        );
    }
}

#[test]
fn issued_credit_carries_the_session_pinned_url_index_every_turn() {
    let mut source: Box<dyn ConversationSource> =
        block_on_source(common::synthetic_prepared_source(3, 1, 1, None, "model"));
    let first = source
        .next(Some("session".into()))
        .unwrap()
        .build_first_turn(None, Default::default())
        .unwrap();
    let seen = Rc::new(RefCell::new(Vec::new()));
    let workload: Rc<dyn Workload> = Rc::new(CreditInspectWorkload {
        source: Rc::new(RefCell::new(source)),
        first,
        seen: seen.clone(),
    });
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), 1, 0);
    let selector = RoundRobinUrlSelector::new(vec!["http://a".into(), "http://b".into()]).unwrap();
    let report = run_sim_with_policies(
        clock,
        workload,
        dispatcher,
        StopConfig::default(),
        false,
        ScheduledAncillaryPolicies {
            url_selector: Some(Box::new(selector)),
            ..ScheduledAncillaryPolicies::default()
        },
    );

    assert_eq!(report.turns.len(), 3);
    // A round-robin selector that advanced on every turn would produce
    // [Some(0), Some(1), Some(0)]; the session pin must keep every turn on
    // the index the selector chose at turn zero.
    assert_eq!(
        *seen.borrow(),
        vec![(0, Some(0)), (1, Some(0)), (2, Some(0))]
    );
}

#[test]
fn fixed_absolute_timestamp_in_the_past_fires_on_response_return() {
    let source = block_on_source(common::prepared_source_from_conversations(
        serde_json::json!([
            {"session_id":"late","turns":[
              {"timestamp":0,"text":"hi","output_length":1},
              {"timestamp":20,"text":"hi","output_length":1}
            ]}
        ]),
        "model",
        1,
    ));
    let workload: Rc<dyn Workload> = Rc::new(
        FixedScheduleWorkload::new(
            source,
            Rc::new(
                DatasetFixedScheduleSource::new(FixedScheduleConfig {
                    auto_offset_timestamps: true,
                    start_offset_ms: None,
                })
                .unwrap(),
            ),
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        )
        .unwrap(),
    );
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), 50_000_000, 0);
    let report = run_sim(
        clock,
        workload,
        dispatcher,
        aiperf_workloads::timing::StopConfig::default(),
        false,
    );
    assert_eq!(report.turns[1].scheduled_offset_ns, 20_000_000);
    assert_eq!(report.turns[1].issued_offset_ns, 50_000_000);
    assert_eq!(report.schedule_timing.max_issue_lateness_ms, 30.0);
}

#[test]
fn user_centric_seed_churn_and_per_user_pacing_match_the_contract() {
    let source = block_on_source(common::synthetic_prepared_source(3, 2, 1, None, "model"));
    let workload: Rc<dyn Workload> = Rc::new(
        UserCentricWorkload::new(
            UserCentricConfig {
                num_users: 2,
                request_rate: 20.0,
                concurrency: None,
                prefill_concurrency: None,
            },
            source,
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        )
        .unwrap(),
    );
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), 10_000_000, 0);
    let report = run_sim(
        clock,
        workload,
        dispatcher,
        aiperf_workloads::timing::StopConfig {
            total_expected_requests: Some(8),
            expected_num_sessions: None,
            expected_duration_ns: None,
        },
        true,
    );

    assert_eq!(report.performance.request_counts.num_requests, 8);
    assert_eq!(report.schedule_timing.issued_turns, 8);
    assert_eq!(report.schedule_timing.early_turns, 0);
    assert_eq!(report.schedule_timing.max_issue_lateness_ms, 0.0);
    let first_turns = report
        .turns
        .iter()
        .filter(|record| record.turn_index == 0)
        .map(|record| record.issued_offset_ns / 1_000_000)
        .collect::<Vec<_>>();
    assert_eq!(first_turns, vec![0, 50, 150, 300]);

    for correlation_id in report
        .turns
        .iter()
        .map(|record| record.x_correlation_id.clone())
        .collect::<std::collections::HashSet<_>>()
    {
        let times = report
            .turns
            .iter()
            .filter(|record| record.x_correlation_id == correlation_id)
            .map(|record| record.issued_offset_ns)
            .collect::<Vec<_>>();
        for gap in times.windows(2) {
            assert!(gap[1] - gap[0] >= 100_000_000);
        }
    }
}

#[test]
fn user_centric_optional_concurrency_caps_live_sessions() {
    let source = block_on_source(common::synthetic_prepared_source(2, 2, 1, None, "model"));
    let workload: Rc<dyn Workload> = Rc::new(
        UserCentricWorkload::new(
            UserCentricConfig {
                num_users: 4,
                request_rate: 100.0,
                concurrency: Some(2),
                prefill_concurrency: None,
            },
            source,
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        )
        .unwrap(),
    );
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), 50_000_000, 0);
    let report = run_sim(
        clock,
        workload,
        dispatcher.clone(),
        aiperf_workloads::timing::StopConfig {
            total_expected_requests: Some(10),
            expected_num_sessions: None,
            expected_duration_ns: None,
        },
        true,
    );
    assert_eq!(report.performance.request_counts.num_requests, 10);
    assert!(dispatcher.max_active.get() <= 2);
}

#[test]
fn user_centric_prefill_serializes_turns_on_first_token() {
    // With `prefill_concurrency = 1`, user B's first turn (due one
    // stagger after user A's, at t=50ms) must wait for user A's first token
    // (t=75ms) before it may issue, because A still holds the only prefill
    // slot. Python AIPerf parity: every turn acquires a prefill slot, released
    // on TTFT.
    let source = block_on_source(common::synthetic_prepared_source(3, 2, 1, None, "model"));
    let workload: Rc<dyn Workload> = Rc::new(
        UserCentricWorkload::new(
            UserCentricConfig {
                num_users: 2,
                request_rate: 20.0,
                concurrency: None,
                prefill_concurrency: Some(1),
            },
            source,
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        )
        .unwrap(),
    );
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), 75_000_000, 5_000_000);
    let report = run_sim(
        clock,
        workload,
        dispatcher,
        aiperf_workloads::timing::StopConfig {
            total_expected_requests: Some(2),
            expected_num_sessions: None,
            expected_duration_ns: None,
        },
        true,
    );
    let first_turns = report
        .turns
        .iter()
        .filter(|record| record.turn_index == 0)
        .map(|record| record.issued_offset_ns / 1_000_000)
        .collect::<Vec<_>>();
    assert_eq!(
        first_turns,
        vec![0, 75],
        "user B's first turn must hold for user A's first token when one prefill slot is shared"
    );
}

#[test]
fn user_centric_prefill_serializes_continuations_on_first_token() {
    // Continuation arm: Python AIPerf acquires a prefill slot on EVERY
    // turn, so a continuation due while the only slot is held must wait for the
    // in-flight turn's first token instead of issuing at its paced instant. A
    // user's continuation is materialized at its own turn's terminal (already
    // past that turn's TTFT release), so the contention a continuation can
    // actually observe comes from another user's turn holding the slot.
    //
    // The 3-turn corpus seeds two initial users (plan_user_centric): a fresh
    // user at order 0 (t=0, three turns to send) and an aged user at order 1
    // (t=50ms, one final turn). With one slot and a 75ms prefill hold:
    // the fresh user's turn 0 (t=0) holds the slot until t=75; the aged user's
    // only turn (due t=50) parks and issues at t=75, holding until t=150; the
    // fresh user's continuation is materialized at its turn 0 terminal (t=75),
    // paced to max(75, 0+100) = t=100 — mid-hold — so it must park behind the
    // aged user's turn and issue at t=150, not t=100.
    let source = block_on_source(common::synthetic_prepared_source(3, 2, 1, None, "model"));
    let workload: Rc<dyn Workload> = Rc::new(
        UserCentricWorkload::new(
            UserCentricConfig {
                num_users: 2,
                request_rate: 20.0,
                concurrency: None,
                prefill_concurrency: Some(1),
            },
            source,
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        )
        .unwrap(),
    );
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), 75_000_000, 5_000_000);
    let report = run_sim(
        clock,
        workload,
        dispatcher,
        aiperf_workloads::timing::StopConfig {
            total_expected_requests: Some(3),
            expected_num_sessions: None,
            expected_duration_ns: None,
        },
        true,
    );
    let issued = report
        .turns
        .iter()
        .map(|record| (record.turn_index, record.issued_offset_ns / 1_000_000))
        .collect::<Vec<_>>();
    assert_eq!(
        issued,
        vec![(0, 0), (0, 75), (1, 150)],
        "the fresh user's continuation due at t=100ms must wait for the prefill slot \
         the aged user's turn holds until t=150ms"
    );
}

#[test]
fn user_centric_prefill_releases_on_terminal_without_a_first_token() {
    // Terminal fallback: a response that never produces a first token
    // (an empty response, an error, or a cancellation) must still free the
    // prefill slot through the terminal callback — otherwise one such turn
    // would park the whole pool and the run would deadlock. With no
    // first-token event anywhere, the second user's turn can only have been
    // admitted by the terminal release.
    let source = block_on_source(common::synthetic_prepared_source(3, 2, 1, None, "model"));
    let workload = Rc::new(
        UserCentricWorkload::new(
            UserCentricConfig {
                num_users: 2,
                request_rate: 20.0,
                concurrency: None,
                prefill_concurrency: Some(1),
            },
            source,
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        )
        .unwrap(),
    );
    let prefill = workload.prefill_slots().unwrap();
    let workload_trait: Rc<dyn Workload> = workload;
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::without_first_token(clock.clone(), 75_000_000, 5_000_000);
    let report = run_sim(
        clock,
        workload_trait,
        dispatcher,
        aiperf_workloads::timing::StopConfig {
            total_expected_requests: Some(2),
            expected_num_sessions: None,
            expected_duration_ns: None,
        },
        true,
    );
    let first_turns = report
        .turns
        .iter()
        .filter(|record| record.turn_index == 0)
        .map(|record| record.issued_offset_ns / 1_000_000)
        .collect::<Vec<_>>();
    assert_eq!(
        first_turns,
        vec![0, 75],
        "with no first-token event, the second turn must wait for the terminal fallback release"
    );
    assert_eq!(prefill.stats().acquire_count, 2);
    assert_eq!(prefill.stats().release_count, 2);
}

#[test]
fn user_centric_session_bound_starts_exact_sessions_then_drains_turns() {
    let source = block_on_source(common::synthetic_prepared_source(3, 2, 1, None, "model"));
    let workload: Rc<dyn Workload> = Rc::new(
        UserCentricWorkload::new(
            UserCentricConfig {
                num_users: 2,
                request_rate: 20.0,
                concurrency: None,
                prefill_concurrency: None,
            },
            source,
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        )
        .unwrap(),
    );
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), 10_000_000, 0);
    let report = run_sim(
        clock,
        workload,
        dispatcher,
        aiperf_workloads::timing::StopConfig {
            total_expected_requests: None,
            expected_num_sessions: Some(4),
            expected_duration_ns: None,
        },
        true,
    );
    assert_eq!(
        report
            .turns
            .iter()
            .filter(|turn| turn.turn_index == 0)
            .count(),
        4
    );
    assert_eq!(report.performance.request_counts.num_requests, 10);
}

#[test]
fn user_centric_duration_cancels_future_schedule_but_drains_inflight() {
    let source = block_on_source(common::synthetic_prepared_source(3, 2, 1, None, "model"));
    let workload: Rc<dyn Workload> = Rc::new(
        UserCentricWorkload::new(
            UserCentricConfig {
                num_users: 2,
                request_rate: 20.0,
                concurrency: None,
                prefill_concurrency: None,
            },
            source,
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        )
        .unwrap(),
    );
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), 10_000_000, 0);
    let report = run_sim(
        clock,
        workload,
        dispatcher,
        aiperf_workloads::timing::StopConfig {
            total_expected_requests: None,
            expected_num_sessions: None,
            expected_duration_ns: Some(175_000_000),
        },
        true,
    );
    assert_eq!(
        report
            .turns
            .iter()
            .map(|turn| turn.issued_offset_ns / 1_000_000)
            .collect::<Vec<_>>(),
        vec![0, 50, 100, 150]
    );
    assert_eq!(report.performance.request_counts.completed_requests, 4);
    assert_eq!(report.performance.throughput.wall_time_ms, 175.0);
}

#[test]
fn adaptive_scale_up_interrupts_spawn_sleep_and_uses_new_turn_gap() {
    let source = block_on_source(common::synthetic_prepared_source(3, 2, 1, None, "model"));
    let workload = Rc::new(
        UserCentricWorkload::new(
            UserCentricConfig {
                num_users: 2,
                request_rate: 20.0,
                concurrency: None,
                prefill_concurrency: None,
            },
            source,
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        )
        .unwrap(),
    );
    let control = workload.control();
    let workload_trait: Rc<dyn Workload> = workload;
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), 10_000_000, 0);
    let report_slot = Rc::new(RefCell::new(None));
    let output = report_slot.clone();
    let clock_for_body = clock.clone();
    let outcome = drive_sim(clock, move |_handle| async move {
        let control_clock = clock_for_body.clone();
        tokio::task::spawn_local(async move {
            control_clock.clone().sleep(125_000_000).await;
            control.set_target_users(3, control_clock.now_ns()).unwrap();
        });
        let clock_dyn: Rc<dyn Clock> = clock_for_body;
        let report = run_scheduled_workload(
            workload_trait,
            clock_dyn,
            0,
            dispatcher,
            aiperf_workloads::timing::StopConfig {
                total_expected_requests: Some(10),
                expected_num_sessions: None,
                expected_duration_ns: None,
            },
            true,
        )
        .await
        .unwrap();
        *output.borrow_mut() = Some(report);
    });
    assert!(!outcome.deadlocked);
    let report = Rc::try_unwrap(report_slot)
        .ok()
        .unwrap()
        .into_inner()
        .unwrap();
    assert_eq!(report.user_control.unwrap().target_value, 3);
    assert!(
        report
            .turns
            .iter()
            .any(|turn| turn.turn_index == 0 && turn.scheduled_offset_ns == 125_000_000),
        "scale-up spawn must preempt the prior 150ms heap sleep"
    );
}

/// Exact-clock companion for the two real-mock strategies. The live controls
/// own process/HTTP/TTFT observation; scheduler spacing and lateness have no
/// dependency on host load here.
#[test]
fn real_mock_strategies_have_exact_simclock_timing_companions() {
    let source = block_on_source(common::prepared_source_from_conversations(
        serde_json::json!([
            {"session_id":"a","turns":[
                {"timestamp":0,"text":"a0","output_length":2},
                {"timestamp":140,"text":"a1","output_length":2}
            ]},
            {"session_id":"b","turns":[
                {"timestamp":60,"text":"b0","output_length":2},
                {"delay":30,"text":"b1","output_length":2}
            ]}
        ]),
        "model",
        2,
    ));
    let workload = Rc::new(
        FixedScheduleWorkload::new(
            source,
            Rc::new(
                DatasetFixedScheduleSource::new(FixedScheduleConfig {
                    auto_offset_timestamps: true,
                    start_offset_ms: None,
                })
                .unwrap(),
            ),
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        )
        .unwrap(),
    );
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), 12_000_000, 3_000_000);
    let fixed = run_sim(clock, workload, dispatcher, StopConfig::default(), false);
    assert_eq!(fixed.performance.request_counts.num_requests, 4);
    assert_eq!(fixed.performance.request_counts.completed_requests, 4);
    assert_eq!(fixed.schedule_timing.max_issue_lateness_ms, 0.0);
    assert_eq!(fixed.schedule_timing.mean_ttft_ms, Some(12.0));
    for (id, offsets) in [
        ("a", vec![0, 140_000_000]),
        ("b", vec![60_000_000, 105_000_000]),
    ] {
        assert_eq!(
            fixed
                .turns
                .iter()
                .filter(|t| t.conversation_id.as_deref() == Some(id))
                .map(|t| t.issued_offset_ns)
                .collect::<Vec<_>>(),
            offsets
        );
    }

    let source = block_on_source(common::synthetic_prepared_source(3, 2, 2, None, "model"));
    let workload = Rc::new(
        UserCentricWorkload::new(
            UserCentricConfig {
                num_users: 2,
                request_rate: 20.0,
                concurrency: None,
                prefill_concurrency: None,
            },
            source,
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        )
        .unwrap(),
    );
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), 12_000_000, 3_000_000);
    let user = run_sim(
        clock,
        workload,
        dispatcher,
        StopConfig {
            total_expected_requests: Some(8),
            expected_num_sessions: None,
            expected_duration_ns: None,
        },
        true,
    );
    assert_eq!(user.performance.request_counts.num_requests, 8);
    assert_eq!(user.performance.request_counts.completed_requests, 8);
    assert_eq!(user.schedule_timing.early_turns, 0);
    assert_eq!(user.schedule_timing.max_issue_lateness_ms, 0.0);
    assert_eq!(user.schedule_timing.mean_ttft_ms, Some(12.0));
    assert_eq!(
        user.turns
            .iter()
            .filter(|t| t.turn_index == 0)
            .map(|t| t.scheduled_offset_ns)
            .collect::<Vec<_>>(),
        vec![0, 50_000_000, 150_000_000, 300_000_000]
    );
    for turn in user.turns.iter().filter(|t| t.turn_index > 0) {
        let previous = user
            .turns
            .iter()
            .find(|p| {
                p.x_correlation_id == turn.x_correlation_id && p.turn_index + 1 == turn.turn_index
            })
            .unwrap();
        assert_eq!(
            turn.issued_offset_ns - previous.issued_offset_ns,
            100_000_000
        );
        assert!(turn.issued_offset_ns >= previous.terminal_offset_ns.unwrap());
    }
}

/// A response exceeding the authored gap cannot truncate a session-only run.
#[test]
fn real_mock_slow_continuations_drain_on_exact_simclock_terminals() {
    let source = block_on_source(common::synthetic_prepared_source(3, 2, 2, None, "model"));
    let workload = Rc::new(
        UserCentricWorkload::new(
            UserCentricConfig {
                num_users: 1,
                request_rate: 10.0,
                concurrency: None,
                prefill_concurrency: None,
            },
            source,
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        )
        .unwrap(),
    );
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), 150_000_000, 3_000_000);
    let report = run_sim(
        clock,
        workload,
        dispatcher,
        StopConfig {
            total_expected_requests: None,
            expected_num_sessions: Some(1),
            expected_duration_ns: None,
        },
        true,
    );
    assert_eq!(report.performance.request_counts.completed_requests, 3);
    assert_eq!(report.turns.len(), 3);
    for pair in report.turns.windows(2) {
        assert_eq!(
            pair[1].issued_offset_ns,
            pair[0].terminal_offset_ns.unwrap()
        );
        assert_eq!(
            pair[1].issued_offset_ns - pair[0].issued_offset_ns,
            153_000_000
        );
        assert_eq!(pair[1].x_correlation_id, pair[0].x_correlation_id);
    }
}
