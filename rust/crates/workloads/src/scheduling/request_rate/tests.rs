// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use std::cell::{Cell, RefCell};
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;

use crate::timing::StopConfig;
use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use anyhow::Result;
use async_trait::async_trait;

use super::*;
use crate::scheduling::scheduled::TurnDispatcher;
use crate::scheduling::test_util::{build_prepared_source, synthetic_prepared_source};
use aiperf_core::model::exchange::measure::{ModelResponseMetadata, TurnDispatchOutcome};

struct DrawCountingSource {
    inner: Box<dyn ConversationSource>,
    metadata: Vec<crate::dataset::model::ConversationMetadata>,
    draws: Rc<Cell<usize>>,
    full_passes: Rc<RefCell<Vec<u64>>>,
}

impl ConversationSource for DrawCountingSource {
    fn conversations(
        &self,
    ) -> Box<dyn ExactSizeIterator<Item = &crate::dataset::model::ConversationMetadata> + '_> {
        Box::new(self.metadata.iter())
    }

    fn start_full_pass(&mut self, phase_draw_base: u64) -> Result<()> {
        self.full_passes.borrow_mut().push(phase_draw_base);
        Ok(())
    }

    fn next(
        &mut self,
        correlation_id: Option<String>,
    ) -> Result<aiperf_core::dispatch::turn::SampledSession> {
        self.draws.set(self.draws.get() + 1);
        self.inner.next(correlation_id)
    }

    fn session_for(
        &self,
        conversation_id: &str,
        correlation_id: String,
    ) -> Result<aiperf_core::dispatch::turn::SampledSession> {
        self.inner.session_for(conversation_id, correlation_id)
    }
}

struct DeferredCheckingDispatcher {
    inner: DelayedDispatcher,
    deferred: bool,
}

#[async_trait(?Send)]
impl TurnDispatcher for DeferredCheckingDispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> Result<TurnDispatchOutcome> {
        assert_eq!(turn.deferred_body, self.deferred);
        self.inner
            .dispatch_turn(turn, observer, on_first_token)
            .await
    }
}

#[test]
fn full_pass_realigns_only_when_workload_setup_runs() {
    let inner = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(synthetic_prepared_source(4, 1, 1, Some(0), "m"));
    let metadata = inner.conversations().cloned().collect();
    let full_passes = Rc::new(RefCell::new(Vec::new()));
    let source = DrawCountingSource {
        inner,
        metadata,
        draws: Rc::new(Cell::new(0)),
        full_passes: full_passes.clone(),
    };
    let workload = RequestRateWorkload::with_components(
        Box::new(source),
        Rc::new(RefCell::new(
            make_interval_generator(
                ArrivalPattern::ConcurrencyBurst,
                None,
                None,
                aiperf_core::rng::RngRoot::new(Some(0)),
            )
            .unwrap(),
        )),
        None,
        None,
    )
    .unwrap()
    .with_full_pass(1);
    assert!(
        full_passes.borrow().is_empty(),
        "construction must not realign"
    );
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(workload.setup())
        .unwrap();
    assert_eq!(full_passes.borrow().as_slice(), [1]);
}

#[test]
fn owned_lookahead_retries_without_redrawing_and_stops_at_the_request_budget() {
    for count in [0, 1, 4] {
        for deferred in [false, true] {
            let inner = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(synthetic_prepared_source(1, 8, 4, Some(0), "m"));
            let metadata = inner.conversations().cloned().collect();
            let draws = Rc::new(Cell::new(0));
            let source = DrawCountingSource {
                inner,
                metadata,
                draws: draws.clone(),
                full_passes: Rc::new(RefCell::new(Vec::new())),
            };
            let clock = Rc::new(SimClock::new());
            let runtime_clock: Rc<dyn Clock> = clock.clone();
            let recorded = draws.clone();
            let outcome = drive_sim(clock, move |_handle| async move {
                let slots = Rc::new(SlotPool::new(1));
                let workload = RequestRateWorkload::with_components(
                    Box::new(source),
                    Rc::new(RefCell::new(
                        make_interval_generator(
                            ArrivalPattern::ConcurrencyBurst,
                            None,
                            None,
                            aiperf_core::rng::RngRoot::new(Some(0)),
                        )
                        .unwrap(),
                    )),
                    Some(slots.clone()),
                    None,
                )
                .unwrap()
                .with_deferred_single_turn_bodies(deferred);
                assert_eq!(recorded.get(), 0, "construction must not draw");
                let runtime = crate::scheduling::test_util::scheduled_runtime(
                    runtime_clock.clone(),
                    0,
                    Rc::new(DeferredCheckingDispatcher {
                        inner: DelayedDispatcher {
                            clock: runtime_clock,
                        },
                        deferred,
                    }),
                    StopConfig {
                        total_expected_requests: Some(count),
                        ..StopConfig::default()
                    },
                    true,
                    crate::timing::cancellation::Phase::Profiling,
                );
                workload
                    .cache_next_new_session(
                        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                    )
                    .unwrap();
                assert_eq!(recorded.get(), 1, "execution owns one lookahead");
                let held = slots.try_acquire().unwrap();
                if count > 0 {
                    assert!(matches!(
                        workload.try_issue_new_session(runtime.clone(), 0).unwrap(),
                        NewSessionOutcome::NoSessionSlot
                    ));
                }
                assert_eq!(recorded.get(), 1, "unadmitted ticks retain the lookahead");
                drop(held);
                workload.execute(runtime.clone()).await.unwrap();
                assert!(!runtime.can_issue(true));
                assert!(matches!(
                    workload.try_issue_new_session(runtime, 0).unwrap(),
                    NewSessionOutcome::Stopped
                ));
            });
            assert!(!outcome.deadlocked);
            assert_eq!(
                draws.get(),
                count.max(1) as usize,
                "one initial lookahead, no refill after the final count credit"
            );
        }
    }
}

#[test]
fn actual_multi_turn_stop_cursor_includes_the_unused_lookahead() {
    for (turn_counts, requests, sessions, expected_draws) in [
        (vec![5, 1], Some(3), Some(2), 2),
        (vec![1, 5], Some(3), Some(2), 3),
        (vec![2, 2, 2, 2], None, Some(4), 5),
    ] {
        let conversations: Vec<_> = turn_counts
            .iter()
            .enumerate()
            .map(|(root, turns)| {
                let turns: Vec<_> = (0..*turns)
                    .map(|turn| {
                        serde_json::json!({
                            "text": format!("root {root} turn {turn}"),
                            "output_length": 1,
                        })
                    })
                    .collect();
                serde_json::json!({
                    "session_id": format!("root{root}"),
                    "turns": turns,
                })
            })
            .collect();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let inner = runtime.block_on(build_prepared_source(
            serde_json::Value::Array(conversations),
            "m",
            1,
        ));
        let metadata = inner.conversations().cloned().collect();
        let draws = Rc::new(Cell::new(0));
        let source = DrawCountingSource {
            inner,
            metadata,
            draws: draws.clone(),
            full_passes: Rc::new(RefCell::new(Vec::new())),
        };
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let outcome = drive_sim(clock, move |_handle| async move {
            let workload = RequestRateWorkload::with_components(
                Box::new(source),
                Rc::new(RefCell::new(
                    make_interval_generator(
                        ArrivalPattern::ConcurrencyBurst,
                        None,
                        None,
                        aiperf_core::rng::RngRoot::new(Some(0)),
                    )
                    .unwrap(),
                )),
                Some(Rc::new(SlotPool::new(1))),
                None,
            )
            .unwrap();
            let runtime = crate::scheduling::test_util::scheduled_runtime(
                runtime_clock.clone(),
                0,
                Rc::new(DelayedDispatcher {
                    clock: runtime_clock,
                }),
                StopConfig {
                    total_expected_requests: requests,
                    expected_num_sessions: sessions,
                    ..StopConfig::default()
                },
                true,
                crate::timing::cancellation::Phase::Profiling,
            );
            workload.execute(runtime).await.unwrap();
        });
        assert!(!outcome.deadlocked);
        assert_eq!(
            draws.get(),
            expected_draws,
            "turns {turn_counts:?}, requests {requests:?}, sessions {sessions:?}"
        );
    }
}

#[test]
fn lifecycle_refusal_stops_without_retrying_the_consumed_lookahead() {
    struct LifecycleStop {
        stopped: Cell<bool>,
        accepted: Cell<usize>,
        refused: Cell<usize>,
        returned: Cell<usize>,
    }

    impl crate::scheduling::scheduled::TurnLifecycleObserver for LifecycleStop {
        fn has_phase_ended(&self) -> bool {
            self.stopped.get()
        }

        fn on_issue(&self, _turn: &TurnToSend) -> bool {
            if self.stopped.get() {
                self.refused.set(self.refused.get() + 1);
                false
            } else {
                self.accepted.set(self.accepted.get() + 1);
                true
            }
        }

        fn on_first_token(&self, _uuid: uuid::Uuid) {}

        fn on_terminal(
            &self,
            _credit: &aiperf_core::model::exchange::credit::IssuedCredit,
            outcome: &TurnDispatchOutcome,
        ) {
            assert_eq!(outcome.terminal, ReplayTerminalStatus::Failed);
            self.returned.set(self.returned.get() + 1);
            self.stopped.set(true);
        }
    }

    // Cover both refusal of the initial lookahead and a phase owner stopping
    // after an error, independently of the runtime's still-open local counter.
    for refuse_initial in [true, false] {
        let inner = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(synthetic_prepared_source(1, 8, 4, Some(0), "m"));
        let metadata = inner.conversations().cloned().collect();
        let draws = Rc::new(Cell::new(0));
        let source = DrawCountingSource {
            inner,
            metadata,
            draws: draws.clone(),
            full_passes: Rc::new(RefCell::new(Vec::new())),
        };
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let outcome = drive_sim(clock, move |_handle| async move {
            let workload = RequestRateWorkload::new(
                RequestRateConfig {
                    arrival_pattern: ArrivalPattern::ConcurrencyBurst,
                    request_rate: None,
                    arrival_smoothness: None,
                    session_concurrency: Some(4),
                    prefill_concurrency: Some(4),
                    seed: 0,
                },
                Box::new(source),
            )
            .unwrap();
            let runtime = crate::scheduling::test_util::scheduled_runtime(
                runtime_clock.clone(),
                0,
                Rc::new(ScriptedDispatcher {
                    clock: runtime_clock,
                    result: ScriptedResult::Terminal(ReplayTerminalStatus::Failed),
                }),
                StopConfig {
                    total_expected_requests: Some(100),
                    ..StopConfig::default()
                },
                true,
                crate::timing::cancellation::Phase::Profiling,
            );
            let observer = Rc::new(LifecycleStop {
                stopped: Cell::new(refuse_initial),
                accepted: Cell::new(0),
                refused: Cell::new(0),
                returned: Cell::new(0),
            });
            runtime.set_turn_lifecycle_observer(observer.clone());

            workload
                .execute(runtime.clone())
                .await
                .expect("lifecycle refusal must not create a cached-session failure");
            assert!(
                runtime.can_issue(true),
                "the local count is not the stop owner"
            );
            assert!(runtime.has_phase_ended(), "the lifecycle owns the stop");
            assert_eq!(observer.refused.get(), 1, "a refused turn is never retried");
            assert_eq!(observer.returned.get(), observer.accepted.get());
            assert_eq!(observer.accepted.get() == 0, refuse_initial);
            assert_eq!(draws.get(), observer.accepted.get() + 1);
            assert!(workload.next_new_turn.borrow().is_none());
            assert!(workload.state.session_guards.borrow().is_empty());
            assert_eq!(workload.session_slots().unwrap().effective_slots(), 4);
            assert_eq!(workload.prefill_slots().unwrap().effective_slots(), 4);
        });
        assert!(!outcome.deadlocked);
    }
}

#[test]
fn lazy_sampler_construction_still_rejects_empty_and_zero_turn_metadata() {
    for empty in [false, true] {
        let inner = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(synthetic_prepared_source(1, 8, 4, Some(0), "m"));
        let mut metadata: Vec<_> = inner.conversations().cloned().collect();
        if empty {
            metadata.clear();
        } else {
            metadata[0].turns.clear();
        }
        let draws = Rc::new(Cell::new(0));
        let result = RequestRateWorkload::with_components(
            Box::new(DrawCountingSource {
                inner,
                metadata,
                draws: draws.clone(),
                full_passes: Rc::new(RefCell::new(Vec::new())),
            }),
            Rc::new(RefCell::new(
                make_interval_generator(
                    ArrivalPattern::ConcurrencyBurst,
                    None,
                    None,
                    aiperf_core::rng::RngRoot::new(Some(0)),
                )
                .unwrap(),
            )),
            None,
            None,
        );
        let error = result.err().unwrap().to_string();
        assert!(error.contains(if empty {
            "dataset cannot be empty"
        } else {
            "has no turns"
        }));
        assert_eq!(draws.get(), 0, "validation must fail before drawing");
    }
}

struct ConnectBackoffDispatcher {
    clock: Rc<dyn Clock>,
    admissions: Rc<RefCell<Vec<i64>>>,
    kinds: Vec<Option<&'static str>>,
}

#[async_trait(?Send)]
impl TurnDispatcher for ConnectBackoffDispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> Result<TurnDispatchOutcome> {
        let now_ns = self.clock.now_ns();
        let index = self.admissions.borrow().len();
        self.admissions.borrow_mut().push(now_ns);
        let kind = self.kinds[index.min(self.kinds.len() - 1)];
        let terminal = if kind.is_some() {
            ReplayTerminalStatus::Failed
        } else {
            ReplayTerminalStatus::Completed
        };
        observer.on_terminal(turn.uuid, terminal);
        Ok(TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            start_ns: now_ns,
            end_ns: now_ns,
            last_content_ns: None,
            terminal,
            response_text: String::new(),
            model_response: ModelResponseMetadata {
                error_kind: kind.map(str::to_owned),
                ..Default::default()
            },
            chat_capture: None,
            prompt_tokens: None,
            completion_tokens: None,
            http: Default::default(),
        })
    }
}

fn connect_backoff_admissions(
    kinds: Vec<Option<&'static str>>,
    count: u64,
    duration_ns: Option<i64>,
) -> Vec<i64> {
    connect_backoff_admissions_with_notice(
        kinds,
        count,
        duration_ns,
        Arc::new(AtomicBool::new(false)),
    )
}

fn connect_backoff_admissions_with_notice(
    kinds: Vec<Option<&'static str>>,
    count: u64,
    duration_ns: Option<i64>,
    notice: Arc<AtomicBool>,
) -> Vec<i64> {
    admission_times_with_backoff(
        kinds,
        count,
        duration_ns,
        notice,
        true,
        ArrivalPattern::ConcurrencyBurst,
        None,
    )
}

/// The same drive with the opt-in backoff explicitly set either way, so the
/// default-off parity path never depends on ambient environment.
fn admission_times_with_backoff(
    kinds: Vec<Option<&'static str>>,
    count: u64,
    duration_ns: Option<i64>,
    notice: Arc<AtomicBool>,
    connect_failure_backoff: bool,
    arrival_pattern: ArrivalPattern,
    request_rate: Option<f64>,
) -> Vec<i64> {
    let source = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(synthetic_prepared_source(1, 8, 4, Some(0), "m"));
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let admissions = Rc::new(RefCell::new(Vec::new()));
    let recorded = admissions.clone();
    drive_sim(clock, move |_handle| async move {
        let workload = RequestRateWorkload::new(
            RequestRateConfig {
                arrival_pattern,
                request_rate,
                arrival_smoothness: None,
                session_concurrency: Some(1),
                prefill_concurrency: None,
                seed: 0,
            },
            source,
        )
        .unwrap();
        let workload = workload
            .with_connect_backoff_notice(notice)
            .with_connect_failure_backoff(connect_failure_backoff);
        let runtime = crate::scheduling::test_util::scheduled_runtime(
            runtime_clock.clone(),
            0,
            Rc::new(ConnectBackoffDispatcher {
                clock: runtime_clock,
                admissions: recorded,
                kinds,
            }),
            StopConfig {
                total_expected_requests: Some(count),
                expected_duration_ns: duration_ns,
                ..Default::default()
            },
            true,
            crate::timing::cancellation::Phase::Profiling,
        );
        workload.execute(runtime).await.unwrap();
    });
    Rc::try_unwrap(admissions).unwrap().into_inner()
}

/// One phase's view of a run-scoped sequential cursor, as production's
/// `RunScopedSampler` shares one sampler across every phase of a run.
struct SharedCursorSource {
    inner: Box<dyn ConversationSource>,
    ids: Vec<String>,
    cursor: Rc<Cell<usize>>,
}

impl ConversationSource for SharedCursorSource {
    fn conversations(
        &self,
    ) -> Box<dyn ExactSizeIterator<Item = &crate::dataset::model::ConversationMetadata> + '_> {
        self.inner.conversations()
    }

    fn next(
        &mut self,
        x_correlation_id: Option<String>,
    ) -> Result<aiperf_core::dispatch::turn::SampledSession> {
        let position = self.cursor.get();
        self.cursor.set(position + 1);
        let id = &self.ids[position % self.ids.len()];
        self.inner.session_for(
            id,
            x_correlation_id.unwrap_or_else(|| format!("correlation-{position}")),
        )
    }

    fn session_for(
        &self,
        conversation_id: &str,
        x_correlation_id: String,
    ) -> Result<aiperf_core::dispatch::turn::SampledSession> {
        self.inner.session_for(conversation_id, x_correlation_id)
    }
}

/// Records each dispatched turn's conversation id and completes it at once.
struct RecordingDispatcher {
    clock: Rc<dyn Clock>,
    sent: Rc<RefCell<Vec<String>>>,
}

#[async_trait(?Send)]
impl TurnDispatcher for RecordingDispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> Result<TurnDispatchOutcome> {
        let now_ns = self.clock.now_ns();
        self.sent.borrow_mut().push(turn.conversation_id.clone());
        observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
        Ok(TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            start_ns: now_ns,
            end_ns: now_ns,
            last_content_ns: None,
            terminal: ReplayTerminalStatus::Completed,
            response_text: String::new(),
            model_response: ModelResponseMetadata::default(),
            chat_capture: None,
            prompt_tokens: None,
            completion_tokens: None,
            http: Default::default(),
        })
    }
}

/// A count-bound warmup followed by a count-bound profiling phase over one
/// run-scoped sequential sampler sends exactly the oracle's sequence: the
/// first `warmup` corpus positions, then the next `profiling` positions
/// (wrapping), with no draw lost at the boundary. Both workloads are built
/// before either executes, as the phase plans are, so neither a
/// construction-time draw nor a re-sample after the warmup's final credit
/// may take a session out of the sequence (Python `execute_phase` draws on
/// start; `try_issue_credit` returns False on the
/// final credit and the loop exits without re-sampling).
#[test]
fn warmup_then_profiling_continue_one_sequential_draw_sequence() {
    const ENTRIES: usize = 30;
    const WARMUP: u64 = 5;
    const PROFILING: u64 = 30;
    let ids: Vec<String> = (0..ENTRIES).map(|index| format!("s{index:02}")).collect();
    let entries: Vec<(&str, f64)> = ids.iter().map(|id| (id.as_str(), 0.0)).collect();
    let build_inner = || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(crate::scheduling::test_util::timestamped_prepared_source(
                &entries, "m",
            ))
    };
    let cursor = Rc::new(Cell::new(0));
    let sources: Vec<Box<dyn ConversationSource>> = (0..2)
        .map(|_| {
            Box::new(SharedCursorSource {
                inner: build_inner(),
                ids: ids.clone(),
                cursor: cursor.clone(),
            }) as Box<dyn ConversationSource>
        })
        .collect();
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let sent = Rc::new(RefCell::new(Vec::new()));
    let recorded = sent.clone();
    drive_sim(clock, move |_handle| async move {
        let workloads: Vec<RequestRateWorkload> = sources
            .into_iter()
            .map(|source| {
                RequestRateWorkload::new(
                    RequestRateConfig {
                        arrival_pattern: ArrivalPattern::ConcurrencyBurst,
                        request_rate: None,
                        arrival_smoothness: None,
                        session_concurrency: Some(4),
                        prefill_concurrency: None,
                        seed: 0,
                    },
                    source,
                )
                .unwrap()
            })
            .collect();
        for (workload, requests) in workloads.iter().zip([WARMUP, PROFILING]) {
            let runtime = crate::scheduling::test_util::scheduled_runtime(
                runtime_clock.clone(),
                runtime_clock.now_ns(),
                Rc::new(RecordingDispatcher {
                    clock: runtime_clock.clone(),
                    sent: recorded.clone(),
                }),
                StopConfig {
                    total_expected_requests: Some(requests),
                    ..Default::default()
                },
                true,
                crate::timing::cancellation::Phase::Profiling,
            );
            workload.execute(runtime).await.unwrap();
        }
    });
    let expected: Vec<String> = (0..(WARMUP + PROFILING) as usize)
        .map(|position| ids[position % ENTRIES].clone())
        .collect();
    let mut sent = Rc::try_unwrap(sent).unwrap().into_inner();
    let mut expected_sorted = expected.clone();
    sent[..WARMUP as usize].sort();
    sent[WARMUP as usize..].sort();
    expected_sorted[..WARMUP as usize].sort();
    expected_sorted[WARMUP as usize..].sort();
    assert_eq!(
        sent, expected_sorted,
        "per-phase multisets of the draw sequence"
    );
    assert_eq!(
        cursor.get(),
        (WARMUP + PROFILING) as usize,
        "every draw is issued: none taken at construction or after a final credit"
    );
}

struct OracleTraceSource {
    inner: Box<dyn ConversationSource>,
    sampler: Rc<RefCell<Box<dyn crate::dataset::sampler::Sampler>>>,
    ordinal: Rc<Cell<usize>>,
    phase: &'static str,
    events: Rc<RefCell<Vec<serde_json::Value>>>,
}

impl ConversationSource for OracleTraceSource {
    fn conversations(
        &self,
    ) -> Box<dyn ExactSizeIterator<Item = &crate::dataset::model::ConversationMetadata> + '_> {
        self.inner.conversations()
    }

    fn next(
        &mut self,
        correlation_id: Option<String>,
    ) -> Result<aiperf_core::dispatch::turn::SampledSession> {
        let ordinal = self.ordinal.get();
        self.ordinal.set(ordinal + 1);
        let label = self.sampler.borrow_mut().next();
        self.events.borrow_mut().push(serde_json::json!({
            "kind": "draw", "phase": self.phase, "ordinal": ordinal,
            "conversation_id": label,
        }));
        self.inner.session_for(
            &format!("session_{label:04}"),
            correlation_id.unwrap_or_else(|| format!("draw-{ordinal}")),
        )
    }

    fn session_for(
        &self,
        conversation_id: &str,
        correlation_id: String,
    ) -> Result<aiperf_core::dispatch::turn::SampledSession> {
        self.inner.session_for(conversation_id, correlation_id)
    }
}

struct OracleTraceIntervals {
    inner: Box<dyn IntervalGenerator>,
    phase: &'static str,
    events: Rc<RefCell<Vec<serde_json::Value>>>,
}

impl IntervalGenerator for OracleTraceIntervals {
    fn next_interval_ns(&mut self) -> i64 {
        let interval_ns = self.inner.next_interval_ns();
        self.events.borrow_mut().push(serde_json::json!({
            "kind": "interval", "phase": self.phase, "interval_ns": interval_ns,
        }));
        interval_ns
    }

    fn set_rate(&mut self, rate: f64) -> Result<(), crate::adaptive::intervals::IntervalError> {
        self.inner.set_rate(rate)
    }

    fn rate(&self) -> f64 {
        self.inner.rate()
    }

    fn rate_changes(&self) -> Option<tokio::sync::watch::Receiver<()>> {
        self.inner.rate_changes()
    }
}

#[test]
fn overdue_independent_peers_do_not_draw_replacement() {
    struct UpdateClock {
        sim: Rc<SimClock>,
        intervals: Rc<RefCell<Box<dyn IntervalGenerator>>>,
        events: Rc<RefCell<Vec<serde_json::Value>>>,
        injected: Cell<bool>,
    }

    impl Clock for UpdateClock {
        fn now_ns(&self) -> i64 {
            if !self.injected.get() && self.events.borrow().len() == 1 {
                self.injected.set(true);
                let first = self.events.borrow()[0]["interval_ns"].as_i64().unwrap();
                self.sim.advance_to(first + 1);
                self.intervals.borrow_mut().set_rate(20.0).unwrap();
            }
            self.sim.now_ns()
        }

        fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
            self.sim.clone().sleep(duration_ns)
        }

        fn is_virtual(&self) -> bool {
            true
        }

        fn drive(
            self: std::rc::Rc<Self>,
            body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> aiperf_core::clock::RunOutcome {
            aiperf_core::clock::drive_local(body)
        }
    }

    struct IssueFrontier {
        events: Rc<RefCell<Vec<serde_json::Value>>>,
        frontier: Cell<usize>,
    }

    impl crate::scheduling::scheduled::TurnLifecycleObserver for IssueFrontier {
        fn on_issue(&self, _turn: &TurnToSend) -> bool {
            self.frontier.set(self.events.borrow().len());
            true
        }

        fn on_first_token(&self, _uuid: uuid::Uuid) {}

        fn on_terminal(
            &self,
            _credit: &aiperf_core::model::exchange::credit::IssuedCredit,
            _outcome: &TurnDispatchOutcome,
        ) {
        }
    }

    for pattern in [ArrivalPattern::Poisson, ArrivalPattern::Gamma] {
        for has_peers in [false, true] {
            let events = Rc::new(RefCell::new(Vec::new()));
            let intervals: Rc<RefCell<Box<dyn IntervalGenerator>>> =
                Rc::new(RefCell::new(Box::new(OracleTraceIntervals {
                    inner: make_interval_generator(
                        pattern,
                        Some(10.0),
                        Some(2.0),
                        aiperf_core::rng::RngRoot::new(Some(7)),
                    )
                    .unwrap(),
                    phase: "profiling",
                    events: events.clone(),
                })));
            let source = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(synthetic_prepared_source(1, 2, 1, None, "model"));
            let workload =
                RequestRateWorkload::with_components(source, intervals.clone(), None, None)
                    .unwrap()
                    .with_independent_peers(has_peers);
            let sim = Rc::new(SimClock::new());
            let clock = Rc::new(UpdateClock {
                sim: sim.clone(),
                intervals,
                events: events.clone(),
                injected: Cell::new(false),
            });
            let frontier = Rc::new(IssueFrontier {
                events: events.clone(),
                frontier: Cell::new(0),
            });
            let observed = frontier.clone();
            let checked_clock = clock.clone();
            let outcome = drive_sim(sim, move |_handle| async move {
                let runtime = crate::scheduling::test_util::scheduled_runtime(
                    clock.clone(),
                    0,
                    Rc::new(RecordingDispatcher {
                        clock,
                        sent: Rc::new(RefCell::new(Vec::new())),
                    }),
                    StopConfig {
                        total_expected_requests: Some(1),
                        ..StopConfig::default()
                    },
                    true,
                    crate::timing::cancellation::Phase::Profiling,
                );
                runtime.set_turn_lifecycle_observer(observed);
                workload.execute(runtime.clone()).await.unwrap();
                assert_eq!(runtime.finish(workload.name(), None).turns.len(), 1);
            });
            assert!(!outcome.deadlocked);
            assert!(checked_clock.injected.get());
            println!(
                "pattern={pattern:?} independent_peers={has_peers} frontier={} draws={:?}",
                frontier.frontier.get(),
                events.borrow()
            );
            assert_eq!(
                frontier.frontier.get(),
                if has_peers { 2 } else { 3 },
                "independent overdue exclusion must preserve draws: {pattern:?}"
            );
        }
    }
}

struct OracleTraceDispatcher {
    inner: LatencyDispatcher,
    phase: &'static str,
    credits: Rc<RefCell<Vec<serde_json::Value>>>,
}

#[async_trait(?Send)]
impl TurnDispatcher for OracleTraceDispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> Result<TurnDispatchOutcome> {
        self.credits.borrow_mut().push(serde_json::json!({
            "phase": self.phase,
            "conversation_id": turn.conversation_id.strip_prefix("session_").unwrap().parse::<usize>().unwrap(),
            "draw_ordinal": turn.x_correlation_id.strip_prefix("draw-").unwrap().parse::<usize>().unwrap(),
            "turn_index": turn.turn_index,
        }));
        self.inner
            .dispatch_turn(turn, observer, on_first_token)
            .await
    }
}

/// Actual oracle orchestrator traces distinguish owned lookahead from
/// admission-only sampling. Compare interleaved RNG/sampler events and each
/// issued credit's draw link, not a multiset or repeated-identity sentinel.
#[test]
fn poisson_warmup_lookahead_matches_actual_oracle_draw_and_interval_traces() {
    use crate::dataset::sampler::{RandomSampler, Sampler, SequentialSampler, ShuffleSampler};
    use serde_json::{Value, json};

    let fixture: Value = serde_json::from_str(include_str!(
        "../../../../../contracts/synthetic/v1/sampler_lookahead_traces.json"
    ))
    .unwrap();
    assert_eq!(
        fixture["oracle"]["revision"],
        "62510dc2b2d86a2d7a07be1a4eacdefb03369f89"
    );
    assert_eq!(fixture["cases"].as_array().unwrap().len(), 6);
    for case in fixture["cases"].as_array().unwrap() {
        let seed = fixture["seed"].as_u64().unwrap();
        let root = aiperf_core::rng::RngRoot::new(Some(seed));
        let positions = vec![11, 3, 8, 1];
        let sampler: Box<dyn Sampler> = match case["strategy"].as_str().unwrap() {
            "random" => Box::new(RandomSampler::new(positions, root).unwrap()),
            "shuffle" => Box::new(ShuffleSampler::new(positions, root).unwrap()),
            "sequential" => Box::new(SequentialSampler::new(positions).unwrap()),
            other => panic!("unknown captured strategy {other}"),
        };
        let sampler = Rc::new(RefCell::new(sampler));
        let ordinal = Rc::new(Cell::new(0));
        let events = Rc::new(RefCell::new(Vec::new()));
        let credits = Rc::new(RefCell::new(Vec::new()));
        let turns = case["turns"].as_u64().unwrap() as usize;
        let inner_sources = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                let mut sources = Vec::new();
                for _ in 0..2 {
                    sources.push(
                        crate::scheduling::test_util::position_addressed_multi_turn_source(
                            12, turns, "m",
                        )
                        .await,
                    );
                }
                sources
            });
        let sources: Vec<_> = inner_sources
            .into_iter()
            .zip(["warmup", "profiling"])
            .map(|(inner, phase)| {
                Box::new(OracleTraceSource {
                    inner,
                    sampler: sampler.clone(),
                    ordinal: ordinal.clone(),
                    phase,
                    events: events.clone(),
                }) as Box<dyn ConversationSource>
            })
            .collect();
        let observed_events = events.clone();
        let observed_credits = credits.clone();
        let duration = case["warmup_duration_ns"].as_i64();
        let sessions = case["warmup_sessions"].as_u64();
        let rate = case["request_rate"].as_f64().unwrap();
        let latency_ns = case["return_delay_ns"].as_i64().unwrap();
        let count = fixture["profiling_requests"].as_u64().unwrap();
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let outcome = drive_sim(clock, move |_handle| async move {
            let workloads: Vec<_> = sources
                .into_iter()
                .zip(["warmup", "profiling"])
                .map(|(source, phase)| {
                    RequestRateWorkload::with_components(
                        source,
                        Rc::new(RefCell::new(Box::new(OracleTraceIntervals {
                            inner: make_interval_generator(
                                ArrivalPattern::Poisson,
                                Some(rate),
                                None,
                                root,
                            )
                            .unwrap(),
                            phase,
                            events: observed_events.clone(),
                        })
                            as Box<dyn IntervalGenerator>)),
                        Some(Rc::new(SlotPool::new(1))),
                        None,
                    )
                    .unwrap()
                })
                .collect();
            assert!(
                observed_events.borrow().is_empty(),
                "phase planning cannot draw"
            );
            for (index, (workload, phase)) in
                workloads.iter().zip(["warmup", "profiling"]).enumerate()
            {
                let runtime = crate::scheduling::test_util::scheduled_runtime(
                    runtime_clock.clone(),
                    runtime_clock.now_ns(),
                    Rc::new(OracleTraceDispatcher {
                        inner: LatencyDispatcher {
                            clock: runtime_clock.clone(),
                            latency_ns,
                            dispatched_at: Rc::new(RefCell::new(Vec::new())),
                        },
                        phase,
                        credits: observed_credits.clone(),
                    }),
                    if index == 0 {
                        StopConfig {
                            expected_duration_ns: duration,
                            expected_num_sessions: sessions,
                            ..Default::default()
                        }
                    } else {
                        StopConfig {
                            total_expected_requests: Some(count),
                            ..Default::default()
                        }
                    },
                    true,
                    crate::timing::cancellation::Phase::Profiling,
                );
                workload.execute(runtime).await.unwrap();
            }
        });
        assert!(!outcome.deadlocked);
        assert_eq!(
            json!(*events.borrow()),
            case["events"],
            "interleaved draw order: {case}"
        );
        let expected: Vec<_> = case["credits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|credit| {
                json!({
                    "phase": credit["phase"], "conversation_id": credit["conversation_id"],
                    "draw_ordinal": credit["draw_ordinal"], "turn_index": credit["turn_index"],
                })
            })
            .collect();
        assert_eq!(*credits.borrow(), expected, "credit links: {case}");
    }
}

/// Replays a fixed interval script, then repeats its last interval.
struct ScriptedIntervals {
    script: std::collections::VecDeque<i64>,
    last: i64,
    rate_changes: tokio::sync::watch::Sender<()>,
}

impl crate::adaptive::IntervalGenerator for ScriptedIntervals {
    fn next_interval_ns(&mut self) -> i64 {
        if let Some(next) = self.script.pop_front() {
            self.last = next;
        }
        self.last
    }
    fn set_rate(&mut self, _rate: f64) -> Result<(), crate::adaptive::intervals::IntervalError> {
        Ok(())
    }
    fn rate(&self) -> f64 {
        50.0
    }
    fn rate_changes(&self) -> Option<tokio::sync::watch::Receiver<()>> {
        Some(self.rate_changes.subscribe())
    }
}

/// Completes every turn `latency_ns` after it is dispatched, recording
/// each dispatch time.
struct LatencyDispatcher {
    clock: Rc<dyn Clock>,
    latency_ns: i64,
    dispatched_at: Rc<RefCell<Vec<i64>>>,
}

#[async_trait(?Send)]
impl TurnDispatcher for LatencyDispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> Result<TurnDispatchOutcome> {
        let start_ns = self.clock.now_ns();
        self.dispatched_at.borrow_mut().push(start_ns);
        self.clock.clone().sleep(self.latency_ns).await;
        let end_ns = self.clock.now_ns();
        observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
        Ok(TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            start_ns,
            end_ns,
            last_content_ns: None,
            terminal: ReplayTerminalStatus::Completed,
            response_text: String::new(),
            // Exact empty-text sink count avoids a real pool wait in SimClock.
            model_response: ModelResponseMetadata {
                content: Some(String::new()),
                client_output_tokens: Some(0),
                ..Default::default()
            },
            chat_capture: None,
            prompt_tokens: None,
            completion_tokens: None,
            http: Default::default(),
        })
    }
}

/// A paced tick that finds no free slot is consumed, as Python's loop
/// does (`execute_phase`: the target advances before
/// admission and `try_issue_credit -> None` only yields): a slot freed
/// between ticks admits on the next authored arrival, never at its release.
///
/// Script (ms): first arrival 10, then four zero-length intervals, then
/// 30s. With one slot and a 12 ms request, the tick at 10 admits; the zero
/// ticks all land at 10 while the slot is busy and are spent; the next
/// arrival is 40, after the 22 ms release, so the second request goes out
/// at 40 (holding the past tick and admitting on release would send it at
/// 22).
#[test]
fn paced_ticks_without_a_free_slot_are_consumed_like_the_oracle() {
    const MS: i64 = 1_000_000;
    let source = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(crate::scheduling::test_util::timestamped_prepared_source(
            &[("a", 0.0), ("b", 0.0), ("c", 0.0)],
            "m",
        ));
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let dispatched_at = Rc::new(RefCell::new(Vec::new()));
    let recorded = dispatched_at.clone();
    drive_sim(clock, move |_handle| async move {
        let intervals: Rc<RefCell<Box<dyn crate::adaptive::IntervalGenerator>>> =
            Rc::new(RefCell::new(Box::new(ScriptedIntervals {
                script: [10 * MS, 0, 0, 0, 0, 30 * MS].into(),
                last: 30 * MS,
                rate_changes: tokio::sync::watch::channel(()).0,
            })));
        let workload = RequestRateWorkload::with_components(
            source,
            intervals,
            Some(Rc::new(SlotPool::new(1))),
            None,
        )
        .unwrap();
        let runtime = crate::scheduling::test_util::scheduled_runtime(
            runtime_clock.clone(),
            0,
            Rc::new(LatencyDispatcher {
                clock: runtime_clock,
                latency_ns: 12 * MS,
                dispatched_at: recorded,
            }),
            StopConfig {
                total_expected_requests: Some(3),
                ..Default::default()
            },
            true,
            crate::timing::cancellation::Phase::Profiling,
        );
        workload.execute(runtime).await.unwrap();
    });
    assert_eq!(
        Rc::try_unwrap(dispatched_at).unwrap().into_inner(),
        vec![10 * MS, 40 * MS, 70 * MS]
    );
}

#[test]
fn connect_backoff_notice_is_shared_across_worker_instances_and_phases() {
    use std::sync::atomic::AtomicUsize;
    use tracing_subscriber::layer::{Context, SubscriberExt};
    use tracing_subscriber::{Layer, Registry};

    // Other parallel tests register these same tracing callsites with no
    // subscriber. Isolate trace capture, not the production latch or timing,
    // so that global callsite-cache races cannot suppress this local observer.
    const CHILD_ENV: &str = "Q7B_CONNECT_BACKOFF_NOTICE_TEST_CHILD";
    if std::env::var_os(CHILD_ENV).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                // libtest names are crate-relative; `module_path!()` also names the crate.
                &format!(
                    "{}::connect_backoff_notice_is_shared_across_worker_instances_and_phases",
                    module_path!().split_once("::").unwrap().1
                ),
                "--nocapture",
            ])
            .env(CHILD_ENV, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "isolated notice regression failed:\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr),
        );
        assert!(
            stdout.contains("1 passed"),
            "the child must run exactly this test, not zero: {stdout}"
        );
        return;
    }

    struct NoticeCounter {
        info: Arc<AtomicUsize>,
        debug: Arc<AtomicUsize>,
    }
    impl Layer<Registry> for NoticeCounter {
        fn on_event(&self, event: &tracing::Event<'_>, _context: Context<'_, Registry>) {
            if event.metadata().target() == module_path!().trim_end_matches("::tests") {
                match *event.metadata().level() {
                    tracing::Level::INFO => {
                        self.info.fetch_add(1, Ordering::Relaxed);
                    }
                    tracing::Level::DEBUG => {
                        self.debug.fetch_add(1, Ordering::Relaxed);
                    }
                    _ => {}
                }
            }
        }
    }
    let info = Arc::new(AtomicUsize::new(0));
    let debug = Arc::new(AtomicUsize::new(0));
    let subscriber = Registry::default().with(NoticeCounter {
        info: info.clone(),
        debug: debug.clone(),
    });
    tracing::subscriber::with_default(subscriber, || {
        let notice = Arc::new(AtomicBool::new(false));
        // Provider errors and successes must not consume notice ownership.
        assert_eq!(
            connect_backoff_admissions_with_notice(
                vec![Some("http_error"), Some("timeout"), Some("grpc_rpc"), None],
                4,
                None,
                notice.clone(),
            ),
            vec![0, 0, 0, 0],
        );
        assert!(!notice.load(Ordering::Relaxed));
        assert_eq!(info.load(Ordering::Relaxed), 0);
        // Each phase/worker has a fresh workload and its own timing streak.
        // The success resets timing but never resets the shared disclosure.
        for phase in 0..2 {
            for worker in 0..2 {
                let kind = ["connect_error", "connect", "grpc_connect"][(phase * 2 + worker) % 3];
                assert_eq!(
                    connect_backoff_admissions_with_notice(
                        vec![Some(kind), None, Some(kind)],
                        4,
                        None,
                        notice.clone(),
                    ),
                    vec![0, 250_000_000, 250_000_000, 500_000_000],
                );
            }
        }
        assert_eq!(info.load(Ordering::Relaxed), 1);
        assert_eq!(debug.load(Ordering::Relaxed), 12);
        // A separate run owns a fresh notice even in this same process.
        connect_backoff_admissions(vec![Some("connect_error")], 2, None);
        assert_eq!(info.load(Ordering::Relaxed), 2);
    });
}

#[test]
fn connect_failures_back_off_on_clock_with_five_second_ceiling() {
    for kind in ["connect_error", "connect", "grpc_connect"] {
        assert_eq!(
            connect_backoff_admissions(vec![Some(kind)], 8, None),
            vec![
                0,
                250_000_000,
                750_000_000,
                1_750_000_000,
                3_750_000_000,
                7_750_000_000,
                12_750_000_000,
                17_750_000_000
            ],
            "{kind}"
        );
    }
}

/// The pinned oracle has no connect-failure issuance backoff: repeated
/// transport-connect failures must not delay the next admission. The opt-in
/// default is off, and a disabled workload keeps admitting immediately.
#[test]
fn connect_failures_do_not_delay_admissions_without_the_opt_in() {
    for kind in ["connect_error", "connect", "grpc_connect"] {
        assert_eq!(
            admission_times_with_backoff(
                vec![Some(kind)],
                8,
                None,
                Arc::new(AtomicBool::new(false)),
                false,
                ArrivalPattern::ConcurrencyBurst,
                None,
            ),
            vec![0, 0, 0, 0, 0, 0, 0, 0],
            "{kind}"
        );
    }
}

#[test]
fn connect_failures_preserve_the_constant_rate_grid_without_the_opt_in() {
    for kind in ["connect_error", "connect", "grpc_connect"] {
        assert_eq!(
            admission_times_with_backoff(
                vec![Some(kind)],
                4,
                None,
                Arc::new(AtomicBool::new(false)),
                false,
                ArrivalPattern::Constant,
                Some(4.0),
            ),
            vec![250_000_000, 500_000_000, 750_000_000, 1_000_000_000],
            "repeated {kind} failures must not under-deliver the authored 4 req/s grid"
        );
    }
}

#[test]
fn connect_backoff_resets_after_success_and_ignores_provider_errors() {
    for kind in ["connect_error", "connect", "grpc_connect"] {
        assert_eq!(
            connect_backoff_admissions(
                vec![Some(kind), None, Some(kind), Some("http_error")],
                5,
                None,
            ),
            vec![0, 250_000_000, 250_000_000, 500_000_000, 500_000_000],
            "{kind}"
        );
    }
    for kind in [
        "http_error",
        "http",
        "grpc_rpc",
        "grpc_http",
        "grpc_protocol",
        "grpc_stream",
        "grpc_other",
        "timeout",
        "grpc_requestsendtimeout",
        "grpc_requesttimeout",
        "cancelled",
    ] {
        assert_eq!(
            connect_backoff_admissions(vec![Some(kind)], 4, None),
            vec![0, 0, 0, 0],
            "{kind}"
        );
    }
}

#[test]
fn duration_stop_interrupts_connect_backoff_without_new_failure() {
    for kind in ["connect_error", "connect", "grpc_connect"] {
        assert_eq!(
            connect_backoff_admissions(vec![Some(kind)], 100, Some(300_000_000)),
            vec![0, 250_000_000],
            "{kind}"
        );
    }
}

// Clock that wakes every positive sleep a fixed amount late. This models
// the recurring timer lag that made unconditional re-anchoring
// under-deliver high request rates without depending on wall-clock load.
struct OversleepClock {
    now_ns: Cell<i64>,
    oversleep_ns: i64,
}

impl Clock for OversleepClock {
    fn now_ns(&self) -> i64 {
        self.now_ns.get()
    }

    fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        Box::pin(async move {
            tokio::task::yield_now().await;
            let oversleep_ns = if duration_ns > 0 {
                self.oversleep_ns
            } else {
                0
            };
            self.now_ns.set(
                self.now_ns
                    .get()
                    .saturating_add(duration_ns.max(0))
                    .saturating_add(oversleep_ns),
            );
        })
    }

    fn drive(
        self: std::rc::Rc<Self>,
        body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
    ) -> aiperf_core::clock::RunOutcome {
        aiperf_core::clock::drive_local(body)
    }
}

struct AdmissionRecordingDispatcher {
    clock: Rc<dyn Clock>,
    admissions: Rc<RefCell<Vec<i64>>>,
}

#[async_trait(?Send)]
impl TurnDispatcher for AdmissionRecordingDispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> Result<TurnDispatchOutcome> {
        let now_ns = self.clock.now_ns();
        self.admissions.borrow_mut().push(now_ns);
        observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
        Ok(TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            chat_capture: None,
            start_ns: now_ns,
            end_ns: now_ns,
            last_content_ns: None,
            terminal: ReplayTerminalStatus::Completed,
            response_text: String::new(),
            model_response: ModelResponseMetadata::default(),
            prompt_tokens: None,
            completion_tokens: None,
            http: Default::default(),
        })
    }
}

fn admissions_with_catchup_window(max_catchup_ns: i64) -> Vec<i64> {
    let source = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(synthetic_prepared_source(1, 8, 4, Some(0), "m"));
    let mut workload = RequestRateWorkload::new(
        RequestRateConfig {
            arrival_pattern: ArrivalPattern::Constant,
            request_rate: Some(10_000_000.0),
            arrival_smoothness: None,
            session_concurrency: None,
            prefill_concurrency: None,
            seed: 0,
        },
        source,
    )
    .unwrap();
    workload.max_catchup_ns = max_catchup_ns;
    let workload: Rc<dyn Workload> = Rc::new(workload);
    let clock = Rc::new(OversleepClock {
        now_ns: Cell::new(0),
        oversleep_ns: 150,
    });
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let admissions = Rc::new(RefCell::new(Vec::new()));
    let recorded = admissions.clone();
    let settled = admissions.clone();
    let outcome = clock.drive(Box::pin(async move {
        let runtime = crate::scheduling::test_util::scheduled_runtime(
            runtime_clock.clone(),
            0,
            Rc::new(AdmissionRecordingDispatcher {
                clock: runtime_clock,
                admissions: recorded,
            }),
            StopConfig {
                total_expected_requests: Some(4),
                ..StopConfig::default()
            },
            true,
            crate::timing::cancellation::Phase::Profiling,
        );
        workload.execute(runtime).await.unwrap();
        while settled.borrow().len() < 4 {
            tokio::task::yield_now().await;
        }
    }));
    assert!(!outcome.deadlocked);
    Rc::try_unwrap(admissions).unwrap().into_inner()
}

#[test]
fn workload_catches_up_small_oversleeps_but_zero_window_reanchors() {
    assert_eq!(
        admissions_with_catchup_window(100),
        vec![250, 250, 450, 450]
    );
    assert_eq!(admissions_with_catchup_window(0), vec![250, 250, 500, 500]);
}

#[test]
fn seeded_rate_duration_retains_boundary_arrivals_after_late_phase_start() {
    const PHASE_START: i64 = 141_265_377;
    let intervals = || {
        make_interval_generator(
            ArrivalPattern::Poisson,
            Some(20.0),
            None,
            aiperf_core::rng::RngRoot::new(Some(42)),
        )
        .unwrap()
    };
    let mut reference = intervals();
    let mut target = PHASE_START;
    let mut expected = Vec::new();
    loop {
        target += reference.next_interval_ns();
        if target >= PHASE_START + 2_000_000_000 {
            break;
        }
        expected.push(target);
    }
    assert_eq!(expected.len(), 39);
    assert_eq!(expected[37], 2_015_713_717);
    assert_eq!(expected[38], 2_036_391_593);
    let boot = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let source = boot.block_on(synthetic_prepared_source(1, 8, 2, Some(0), "mock-model"));
    let workload = RequestRateWorkload::with_components(
        source,
        Rc::new(RefCell::new(intervals())),
        None,
        None,
    )
    .unwrap();
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let admissions = Rc::new(RefCell::new(Vec::new()));
    let recorded = admissions.clone();
    let outcome = drive_sim(clock, move |_handle| async move {
        runtime_clock.clone().sleep(PHASE_START).await;
        let runtime = crate::scheduling::test_util::scheduled_runtime(
            runtime_clock.clone(),
            0,
            Rc::new(AdmissionRecordingDispatcher {
                clock: runtime_clock,
                admissions: recorded,
            }),
            StopConfig {
                expected_duration_ns: Some(2_000_000_000),
                ..StopConfig::default()
            },
            true,
            crate::timing::cancellation::Phase::Profiling,
        );
        runtime.set_phase_start_ns(PHASE_START);
        workload.execute(runtime).await.unwrap();
    });
    assert!(!outcome.deadlocked);
    assert_eq!(
        *admissions.borrow(),
        expected,
        "late phase must retain all39 authored arrivals, including pending38/39"
    );
}

#[test]
fn seeded_poisson_issuer_follows_authored_targets_with_peak_three() {
    const REQUESTS: usize = 30;
    const RATE: f64 = 8.0;
    const CLUSTER_NS: i64 = 15_000_000;
    let intervals = || {
        make_interval_generator(
            ArrivalPattern::Poisson,
            Some(RATE),
            None,
            aiperf_core::rng::RngRoot::new(Some(42)),
        )
        .unwrap()
    };
    let mut reference = intervals();
    let mut target = 0;
    let expected: Vec<i64> = (0..REQUESTS)
        .map(|_| {
            target += reference.next_interval_ns();
            target
        })
        .collect();
    // Real pinned oracle draws27/28, not synthetic short gaps. This is the
    // steady-rate tail behind the live ramp fixture's observed peak{2,3}
    // (poisson-cluster-causation.json; exact128-draw proof).
    assert_eq!(expected[27] - expected[26], 10_975_226);
    assert_eq!(expected[28] - expected[27], 3_343_825);
    assert_eq!(expected[28] - expected[26], 14_319_051);

    let boot = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let source = boot.block_on(synthetic_prepared_source(1, 8, 2, Some(0), "mock-model"));
    let workload = RequestRateWorkload::with_components(
        source,
        Rc::new(RefCell::new(intervals())),
        None,
        None,
    )
    .unwrap();
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let admissions = Rc::new(RefCell::new(Vec::new()));
    let recorded = admissions.clone();
    let outcome = drive_sim(clock, move |_handle| async move {
        let runtime = crate::scheduling::test_util::scheduled_runtime(
            runtime_clock.clone(),
            0,
            Rc::new(AdmissionRecordingDispatcher {
                clock: runtime_clock,
                admissions: recorded,
            }),
            StopConfig {
                total_expected_requests: Some(REQUESTS as u64),
                ..StopConfig::default()
            },
            true,
            crate::timing::cancellation::Phase::Profiling,
        );
        workload.execute(runtime).await.unwrap();
    });
    assert!(!outcome.deadlocked);
    let observed = admissions.borrow();
    assert_eq!(
        *observed, expected,
        "every simulated issuance must land on its authored target"
    );
    let mut start = 0;
    let mut max_cluster = 1;
    for end in 1..observed.len() {
        if observed[end] - observed[start] >= CLUSTER_NS {
            start = end;
        }
        max_cluster = max_cluster.max(end - start + 1);
    }
    assert_eq!(
        max_cluster, 3,
        "the seeded schedule itself contains the triple"
    );
}

/// A rate assignment that lands before `execute` (a ramp's `start_rate`, a
/// series' first value, an adaptive controller's initial target) must consume
/// the oracle's replacement draw.
///
/// The oracle's `set_request_rate` sets a sticky event; its rate loop sees it
/// on the first iteration and replaces the pending target with
/// `min(pending, now + draw)`, then adds the ordinary post-wait draw. A
/// subscription created inside `execute` marks the assignment already seen and
/// shifts every seeded arrival by one draw.
#[test]
fn pre_execute_rate_assignment_consumes_the_oracles_replacement_draw() {
    const RATE: f64 = 8.0;
    let intervals = |rate: f64| {
        make_interval_generator(
            ArrivalPattern::Poisson,
            Some(rate),
            None,
            aiperf_core::rng::RngRoot::new(Some(42)),
        )
        .unwrap()
    };
    let mut reference = intervals(RATE);
    let draw1 = reference.next_interval_ns();
    let draw2 = reference.next_interval_ns();
    let draw3 = reference.next_interval_ns();
    let draw4 = reference.next_interval_ns();
    assert_ne!(draw1, draw2, "the discriminator needs distinct draws");
    let first = draw1.min(draw2);

    let boot = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let source = boot.block_on(synthetic_prepared_source(1, 8, 4, Some(0), "mock-model"));
    let intervals: Rc<RefCell<Box<dyn IntervalGenerator>>> =
        Rc::new(RefCell::new(intervals(RATE / 2.0)));
    let workload =
        RequestRateWorkload::with_components(source, intervals.clone(), None, None).unwrap();
    // The phase applies a ramp's initial value after preparing the workload
    // and before `execute`, exactly as the oracle's `start_rate` runs before
    // `execute_phase`.
    intervals.borrow_mut().set_rate(RATE).unwrap();
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let admissions = Rc::new(RefCell::new(Vec::new()));
    let recorded = admissions.clone();
    let outcome = drive_sim(clock, move |_handle| async move {
        let runtime = crate::scheduling::test_util::scheduled_runtime(
            runtime_clock.clone(),
            0,
            Rc::new(AdmissionRecordingDispatcher {
                clock: runtime_clock,
                admissions: recorded,
            }),
            StopConfig {
                total_expected_requests: Some(3),
                ..StopConfig::default()
            },
            true,
            crate::timing::cancellation::Phase::Profiling,
        );
        workload.execute(runtime).await.unwrap();
    });
    assert!(!outcome.deadlocked);
    // Pin the native seeded sequence rather than only its shape. The first
    // target is the smaller of the pre-execute replacement draw and the loop's
    // opening draw; the two later arrivals add the ordinary post-wait draws.
    // A subscription created inside `execute` would skip the replacement draw
    // and shift every arrival by one sample.
    assert_eq!(
        *admissions.borrow(),
        vec![44_720_094, 103_315_395, 177_075_092],
        "seed 42 at 8 req/s must reproduce the oracle's arrival sequence \
         (draw1={draw1} draw2={draw2} draw3={draw3} draw4={draw4})"
    );
    assert_eq!(first, 44_720_094);
    // A schedule that skips the pre-execute draw is one draw shorter; keep it
    // distinct so the literal above cannot pass for the wrong reason.
    assert_ne!(
        *admissions.borrow(),
        vec![draw1, draw1 + draw2, draw1 + draw2 + draw3],
        "the pre-execute assignment must not be skipped"
    );
}

/// Coefficient of variation (stdev/mean) of the inter-arrival gaps of a
/// sorted admission timeline.
fn inter_arrival_cv(sorted: &[i64]) -> f64 {
    let gaps: Vec<f64> = sorted.windows(2).map(|w| (w[1] - w[0]) as f64).collect();
    let mean = gaps.iter().sum::<f64>() / gaps.len() as f64;
    let variance = gaps.iter().map(|g| (g - mean).powi(2)).sum::<f64>() / gaps.len() as f64;
    variance.sqrt() / mean
}

/// Drive `workers` local-pacing workloads with NO shared rate gate — the
/// `independent` dispatch shape — over one SimClock, each stopping after
/// `requests_per_worker` admissions, and return the merged sorted admission
/// timestamps. Every worker's generator gets the SAME seed, matching a
/// seeded production run, where `dataset_build.rs` hands one run root to
/// every worker thread (a `constant` pattern ignores the seed entirely).
/// `stagger_step_ns` gives
/// worker k an arrival stagger of
/// `k * stagger_step_ns`; 0 disables the stagger.
fn merged_independent_admissions(
    pattern: ArrivalPattern,
    sliced_rate: f64,
    workers: usize,
    requests_per_worker: u64,
    stagger_step_ns: i64,
    seed: u64,
) -> Vec<i64> {
    let boot = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let sources: Vec<_> = (0..workers)
        .map(|_| boot.block_on(synthetic_prepared_source(1, 8, 4, Some(0), "m")))
        .collect();

    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let admissions = Rc::new(RefCell::new(Vec::new()));
    let recorded = admissions.clone();
    drive_sim(clock, move |_handle| async move {
        let mut running = Vec::new();
        for (worker, source) in sources.into_iter().enumerate() {
            let workload = RequestRateWorkload::with_components(
                source,
                Rc::new(RefCell::new(
                    make_interval_generator(
                        pattern,
                        Some(sliced_rate),
                        None,
                        aiperf_core::rng::RngRoot::new(Some(seed)),
                    )
                    .unwrap(),
                )),
                None,
                None,
            )
            .unwrap()
            .with_arrival_stagger_ns(stagger_step_ns * worker as i64);
            let runtime = crate::scheduling::test_util::scheduled_runtime(
                runtime_clock.clone(),
                0,
                Rc::new(AdmissionRecordingDispatcher {
                    clock: runtime_clock.clone(),
                    admissions: recorded.clone(),
                }),
                StopConfig {
                    total_expected_requests: Some(requests_per_worker),
                    ..StopConfig::default()
                },
                true,
                crate::timing::cancellation::Phase::Profiling,
            );
            running.push(tokio::task::spawn_local(async move {
                workload.execute(runtime).await
            }));
        }
        for task in running {
            task.await.unwrap().unwrap();
        }
    });
    let mut observed = admissions.borrow().clone();
    assert_eq!(observed.len(), workers * requests_per_worker as usize);
    observed.sort_unstable();
    observed
}

#[test]
fn clustered_independent_pacers_preserve_each_seeded_local_schedule() {
    for pattern in [
        ArrivalPattern::NeymanScott {
            cluster_size: 3.5,
            cluster_span: 0.2,
        },
        ArrivalPattern::BartlettLewis {
            cluster_size: 4.5,
            cluster_span: 0.2,
        },
        ArrivalPattern::Cox {
            intensity_shape: 0.7,
            intensity_interval: 0.2,
        },
    ] {
        let local = merged_independent_admissions(pattern, 20.0, 1, 24, 0, 42);
        let mut expected: Vec<_> = (0..3)
            .flat_map(|worker| local.iter().map(move |at| at + worker * 1_000_000))
            .collect();
        expected.sort_unstable();
        let actual = merged_independent_admissions(pattern, 20.0, 3, 24, 1_000_000, 42);
        assert_eq!(
            actual, expected,
            "{pattern:?}: each independent issuer keeps its local law"
        );
        // Independent superposition deliberately is not the same seed's one
        // aggregate-rate process; centralized dispatch owns that contract.
        let aggregate = merged_independent_admissions(pattern, 60.0, 1, 72, 0, 42);
        assert_ne!(actual, aggregate);
    }
}

/// Each independent request-rate runtime honors its own configured count.
///
/// The four instances share a virtual clock, not admission state, counters or
/// request quotas. This checks each local count independently; it does not
/// exercise cross-worker redistribution or shared-state imbalance.
#[test]
fn independent_request_rate_runtimes_each_honor_their_local_request_count() {
    const WORKERS: usize = 4;
    const REQUESTS_PER_WORKER: u64 = 8;
    let boot = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let sources: Vec<_> = (0..WORKERS)
        .map(|_| boot.block_on(synthetic_prepared_source(1, 8, 4, Some(0), "m")))
        .collect();
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let per_worker: Vec<Rc<RefCell<Vec<i64>>>> = (0..WORKERS)
        .map(|_| Rc::new(RefCell::new(Vec::new())))
        .collect();
    let recorded = per_worker.clone();
    drive_sim(clock, move |_handle| async move {
        let mut running = Vec::new();
        for (worker, source) in sources.into_iter().enumerate() {
            let workload = RequestRateWorkload::with_components(
                source,
                Rc::new(RefCell::new(
                    make_interval_generator(
                        ArrivalPattern::Constant,
                        Some(50.0),
                        None,
                        aiperf_core::rng::RngRoot::new(Some(7)),
                    )
                    .unwrap(),
                )),
                None,
                None,
            )
            .unwrap();
            let runtime = crate::scheduling::test_util::scheduled_runtime(
                runtime_clock.clone(),
                0,
                Rc::new(AdmissionRecordingDispatcher {
                    clock: runtime_clock.clone(),
                    admissions: recorded[worker].clone(),
                }),
                StopConfig {
                    total_expected_requests: Some(REQUESTS_PER_WORKER),
                    ..StopConfig::default()
                },
                true,
                crate::timing::cancellation::Phase::Profiling,
            );
            running.push(tokio::task::spawn_local(async move {
                workload.execute(runtime).await
            }));
        }
        for task in running {
            task.await.unwrap().unwrap();
        }
    });
    for (worker, admissions) in per_worker.iter().enumerate() {
        assert_eq!(
            admissions.borrow().len() as u64,
            REQUESTS_PER_WORKER,
            "worker {worker} emitted a different count than the scheduler was configured with"
        );
    }
}

/// Constant-rate batch shape: `independent`
/// dispatch with no stagger renders a constant rate as W coincident copies
/// of the sliced grid — batches of `workers` simultaneous arrivals every
/// `workers/R` ns — not the uniform `1/R` grid the oracle's single
/// TimingManager issues. The inter-arrival gaps alternate 0 and the
/// thread-period, giving CV ~ sqrt(W-1) ~ 1.73 instead of 0.
#[test]
fn independent_dispatch_constant_without_stagger_fires_coincident_batches() {
    const WORKERS: usize = 4;
    const SLICED_RATE: f64 = 50.0; // a 200/s phase sliced 1/W
    const PER_WORKER: u64 = 8;
    let merged = merged_independent_admissions(
        ArrivalPattern::Constant,
        SLICED_RATE,
        WORKERS,
        PER_WORKER,
        0,
        42,
    );
    let thread_period_ns = 20_000_000i64; // 1 / 50/s
    let expected: Vec<i64> = (1..=PER_WORKER as i64)
        .flat_map(|m| std::iter::repeat_n(m * thread_period_ns, WORKERS))
        .collect();
    assert_eq!(
        merged, expected,
        "un-staggered independent dispatch must pin the bursty shape: \
         every thread fires on the same sliced grid"
    );
    let cv = inter_arrival_cv(&merged);
    assert!(
        cv > 1.7,
        "bursty inter-arrival CV {cv} must far exceed the single-issuer constant grid's 0"
    );
}

/// Post-fix behavior: the same constant phase with the per-thread stagger
/// `k * (thread-period / W)` interleaves the W sliced streams into the
/// EXACT single-issuer grid — every arrival lands on a `1/R_global`
/// multiple, the schedule the oracle's one TimingManager + one generator
/// produces. The only divergence from a lone issuer is the startup
/// transient: the first W-1 grid points are never emitted, because each
/// thread's first fire waits one full sliced period after its stagger.
#[test]
fn independent_dispatch_constant_stagger_reproduces_single_issuer_grid() {
    const WORKERS: usize = 4;
    const SLICED_RATE: f64 = 50.0; // a 200/s phase sliced 1/W
    const PER_WORKER: u64 = 8;
    let grid_step_ns = 5_000_000i64; // 1 / 200/s == thread-period / W
    let merged = merged_independent_admissions(
        ArrivalPattern::Constant,
        SLICED_RATE,
        WORKERS,
        PER_WORKER,
        grid_step_ns,
        42,
    );
    // Grid points 1..=W-1 are the startup transient; the merged stream must
    // then BE the single-issuer 200/s grid with zero jitter.
    let first = WORKERS as i64;
    let expected: Vec<i64> = (first..first + merged.len() as i64)
        .map(|m| m * grid_step_ns)
        .collect();
    assert_eq!(merged, expected);
    assert_eq!(inter_arrival_cv(&merged), 0.0);
}

/// Measured impact for a jittered pattern: every worker's Poisson
/// generator is identically seeded under a seeded run (every thread
/// derives its stream from the same run root), so without a stagger the merged stream is W coincident copies of ONE
/// renewal sequence — gaps {0 x(W-1), Exp(W/R)}, CV ~ sqrt(2W-1) ~ 2.65,
/// far burstier than even a single issuer's 1.0.
///
/// The stagger spreads each coincident batch evenly across one
/// thread-period: the merged gaps become {(W-1) fixed 1/R steps, one
/// residual Exp draw}, a phase-shifted superposition whose CV tends to
/// sqrt(W) = 2.0. Batch-boundary reordering (an Exp draw shorter than the
/// W-1 stagger steps interleaves two batches) pulls the measured value
/// lower — 1.73 at W=4 with this seed. That is a large de-burst but NOT
/// the single-issuer Poisson CV of 1.0: the copies stay perfectly
/// correlated, and exact renewal parity needs `centralized`'s single
/// issuer.
#[test]
fn independent_dispatch_poisson_stagger_debursts_correlated_streams() {
    const WORKERS: usize = 4;
    const SLICED_RATE: f64 = 500.0; // a 2000/s phase sliced 1/W
    const PER_WORKER: u64 = 500;
    const SEED: u64 = 42;
    let bursty = merged_independent_admissions(
        ArrivalPattern::Poisson,
        SLICED_RATE,
        WORKERS,
        PER_WORKER,
        0,
        SEED,
    );
    // k * (thread-period / W): thread-period = 1/500 = 2ms, step = 500us.
    let staggered = merged_independent_admissions(
        ArrivalPattern::Poisson,
        SLICED_RATE,
        WORKERS,
        PER_WORKER,
        500_000,
        SEED,
    );
    let bursty_cv = inter_arrival_cv(&bursty);
    let staggered_cv = inter_arrival_cv(&staggered);
    eprintln!("poisson W={WORKERS}: bursty CV {bursty_cv}, staggered CV {staggered_cv}");
    assert!(
        bursty_cv > 2.3,
        "W coincident copies of one Poisson stream must render far burstier \
         than a single issuer (CV ~ sqrt(2W-1) = 2.65), got {bursty_cv}"
    );
    assert!(
        staggered_cv < 2.0,
        "a phase-shifted superposition of W correlated copies tends to CV \
         sqrt(W) = 2.0 (batch-boundary reordering lowers it further), got {staggered_cv}"
    );
    assert!(
        staggered_cv > 1.4,
        "staggered copies stay perfectly correlated: the merged CV must NOT \
         reach the single-issuer Poisson 1.0 (that needs one issuer), \
         got {staggered_cv}"
    );
    assert!(
        staggered_cv < 0.75 * bursty_cv,
        "staggered CV {staggered_cv} must be well under the bursty CV {bursty_cv}"
    );
}

#[test]
fn runtime_duration_stop_uses_phase_start_not_observer_origin() {
    let clock = Rc::new(OversleepClock {
        now_ns: Cell::new(1_200),
        oversleep_ns: 0,
    });
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let runtime = crate::scheduling::test_util::scheduled_runtime(
        runtime_clock.clone(),
        0,
        Rc::new(AdmissionRecordingDispatcher {
            clock: runtime_clock,
            admissions: Rc::new(RefCell::new(Vec::new())),
        }),
        StopConfig {
            expected_duration_ns: Some(500),
            ..StopConfig::default()
        },
        true,
        crate::timing::cancellation::Phase::Profiling,
    );
    runtime.set_phase_start_ns(1_000);

    assert!(runtime.can_issue(false));
    clock.now_ns.set(1_500);
    assert!(!runtime.can_issue(false));
}

#[test]
fn workload_paces_from_phase_start_not_observer_origin() {
    let source = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(synthetic_prepared_source(1, 8, 4, Some(0), "m"));
    let workload: Rc<dyn Workload> = Rc::new(
        RequestRateWorkload::new(
            RequestRateConfig {
                arrival_pattern: ArrivalPattern::Constant,
                request_rate: Some(10_000_000.0),
                arrival_smoothness: None,
                session_concurrency: None,
                prefill_concurrency: None,
                seed: 0,
            },
            source,
        )
        .unwrap(),
    );
    let clock = Rc::new(OversleepClock {
        now_ns: Cell::new(0),
        oversleep_ns: 0,
    });
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let admissions = Rc::new(RefCell::new(Vec::new()));
    let recorded = admissions.clone();
    let settled = admissions.clone();
    let outcome = clock.drive(Box::pin(async move {
        let runtime = crate::scheduling::test_util::scheduled_runtime(
            runtime_clock.clone(),
            0,
            Rc::new(AdmissionRecordingDispatcher {
                clock: runtime_clock,
                admissions: recorded,
            }),
            StopConfig {
                total_expected_requests: Some(1),
                ..StopConfig::default()
            },
            true,
            crate::timing::cancellation::Phase::Profiling,
        );
        runtime.set_phase_start_ns(1_000);
        workload.execute(runtime).await.unwrap();
        while settled.borrow().is_empty() {
            tokio::task::yield_now().await;
        }
    }));
    assert!(!outcome.deadlocked);
    assert_eq!(admissions.borrow().as_slice(), [1_100]);
}

struct DelayedDispatcher {
    clock: Rc<dyn Clock>,
}

#[async_trait(?Send)]
impl TurnDispatcher for DelayedDispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> Result<TurnDispatchOutcome> {
        // Mirror a sink's exact-text count before the simulated timeline.
        let client_output_tokens = aiperf_core::model::exchange::TextTokenizer::count(
            &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
            "answer",
        )?;
        self.clock.clone().sleep(1).await;
        observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
        Ok(TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            chat_capture: None,
            start_ns: self.clock.now_ns().saturating_sub(1),
            end_ns: self.clock.now_ns(),
            last_content_ns: None,
            terminal: ReplayTerminalStatus::Completed,
            response_text: "answer".into(),
            model_response: ModelResponseMetadata {
                content: Some("answer".into()),
                client_output_tokens: Some(client_output_tokens),
                ..Default::default()
            },
            prompt_tokens: None,
            completion_tokens: None,
            http: Default::default(),
        })
    }
}

#[test]
fn closed_loop_issues_continuations_when_session_slot_is_full() {
    // Build the native dataset source on a throwaway runtime before the
    // deterministic sim driver takes over the executor.
    let source = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(synthetic_prepared_source(2, 8, 4, Some(0), "m"));
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_handle| async move {
        let workload = RequestRateWorkload::new(
            RequestRateConfig {
                arrival_pattern: ArrivalPattern::ConcurrencyBurst,
                request_rate: None,
                arrival_smoothness: None,
                session_concurrency: Some(1),
                prefill_concurrency: None,
                seed: 0,
            },
            source,
        )
        .unwrap();
        let runtime = crate::scheduling::test_util::scheduled_runtime(
            runtime_clock.clone(),
            0,
            Rc::new(DelayedDispatcher {
                clock: runtime_clock,
            }),
            StopConfig {
                total_expected_requests: Some(4),
                ..StopConfig::default()
            },
            true,
            crate::timing::cancellation::Phase::Profiling,
        );

        workload.execute(runtime).await.unwrap();
    });

    assert!(!outcome.deadlocked);
}

/// Dispatcher whose every turn ends in the scripted way, so failure-policy
/// behavior can be exercised deterministically under `SimClock`.
enum ScriptedResult {
    /// Real transport failure: `dispatch_turn` returns `Err`. The runtime
    /// synthesizes a `Failed` terminal (the resilient path) before invoking
    /// the completion hook.
    TransportError,
    /// A terminal outcome the dispatcher reports as `Ok` (e.g. a
    /// cancellation), so the hook sees the exact `ReplayTerminalStatus`.
    Terminal(ReplayTerminalStatus),
}

struct ScriptedDispatcher {
    clock: Rc<dyn Clock>,
    result: ScriptedResult,
}

#[async_trait(?Send)]
impl TurnDispatcher for ScriptedDispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> Result<TurnDispatchOutcome> {
        self.clock.clone().sleep(1).await;
        match &self.result {
            ScriptedResult::TransportError => {
                Err(anyhow!("scripted transport failure for {:?}", turn.uuid))
            }
            ScriptedResult::Terminal(terminal) => {
                observer.on_terminal(turn.uuid, *terminal);
                Ok(TurnDispatchOutcome {
                    completion_error:
                        aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                    chat_capture: None,
                    start_ns: self.clock.now_ns().saturating_sub(1),
                    end_ns: self.clock.now_ns(),
                    last_content_ns: None,
                    terminal: *terminal,
                    response_text: String::new(),
                    model_response: ModelResponseMetadata::default(),
                    prompt_tokens: None,
                    completion_tokens: None,
                    http: Default::default(),
                })
            }
        }
    }
}

fn run_single_turn_with_policy(result: ScriptedResult, on_failure: OnFailure) -> Result<()> {
    let source = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(synthetic_prepared_source(1, 8, 4, Some(0), "m"));
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let mut captured: Option<Result<()>> = None;
    let captured_slot = &mut captured;
    drive_sim(clock, move |_handle| {
        let source = source;
        async move {
            let workload = RequestRateWorkload::new(
                RequestRateConfig {
                    arrival_pattern: ArrivalPattern::ConcurrencyBurst,
                    request_rate: None,
                    arrival_smoothness: None,
                    session_concurrency: Some(1),
                    prefill_concurrency: None,
                    seed: 0,
                },
                source,
            )
            .unwrap()
            .with_failure_policy(on_failure);
            let runtime = crate::scheduling::test_util::scheduled_runtime(
                runtime_clock.clone(),
                0,
                Rc::new(ScriptedDispatcher {
                    clock: runtime_clock,
                    result,
                }),
                StopConfig {
                    total_expected_requests: Some(3),
                    ..StopConfig::default()
                },
                true,
                crate::timing::cancellation::Phase::Profiling,
            );
            *captured_slot = Some(workload.execute(runtime).await);
        }
    });
    captured.expect("workload future ran to completion")
}

#[test]
fn abort_policy_latches_run_on_transport_failure() {
    let result = run_single_turn_with_policy(ScriptedResult::TransportError, OnFailure::Abort);
    assert!(
        result.is_err(),
        "abort-on-failure must bail the run on the first transport failure"
    );
}

#[test]
fn continue_policy_records_failure_and_run_succeeds() {
    let result = run_single_turn_with_policy(ScriptedResult::TransportError, OnFailure::Continue);
    assert!(
        result.is_ok(),
        "resilient policy records failed requests and completes the run"
    );
}

#[test]
fn abort_policy_ignores_cancellation() {
    let result = run_single_turn_with_policy(
        ScriptedResult::Terminal(ReplayTerminalStatus::Canceled),
        OnFailure::Abort,
    );
    assert!(
        result.is_ok(),
        "cancellation is an authored outcome and must not latch abort-on-failure"
    );
}

/// Parse a Python `float.hex()` spelling back to the exact `f64` it encodes.
fn parse_hex_float(text: &str) -> f64 {
    let (mantissa, exponent) = text.split_once('p').expect("hex float exponent");
    let exponent: i32 = exponent.parse().expect("hex float exponent value");
    let mantissa = mantissa.strip_prefix("0x").expect("hex float prefix");
    let (int_part, frac_part) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let mut bits: u64 = 0;
    for digit in int_part.chars().chain(frac_part.chars()) {
        bits = bits * 16 + u64::from(digit.to_digit(16).expect("hex digit"));
    }
    // A `float.hex()` mantissa is at most 53 bits, so the integer is exact and
    // the power-of-two scale introduces no rounding.
    (bits as f64) * 2f64.powi(exponent - 4 * frac_part.len() as i32)
}

/// The `intervals` array records the oracle's per-phase cumulative rounding
/// (`target += interval`, then `round(target * 1e9)`), not a one-shot
/// `round(interval * 1e9)`. The two differ by a nanosecond for draws whose
/// fraction crosses a rounding boundary, so a re-derivation under the one-shot
/// rule must fail here.
#[test]
fn sampler_lookahead_interval_trace_pins_per_phase_cumulative_rounding() {
    use std::collections::BTreeMap;

    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../contracts/synthetic/v1/sampler_lookahead_traces.json"
    ))
    .unwrap();
    for case in fixture["cases"].as_array().unwrap() {
        let mut cumulative: BTreeMap<&str, f64> = BTreeMap::new();
        let mut previous_ns: BTreeMap<&str, i64> = BTreeMap::new();
        for interval in case["intervals"].as_array().unwrap() {
            let phase = interval["phase"].as_str().unwrap();
            let secs = parse_hex_float(interval["seconds_hex"].as_str().unwrap());
            let total = cumulative.get(phase).copied().unwrap_or_default() + secs;
            cumulative.insert(phase, total);
            let rounded = (total * 1e9).round() as i64;
            let previous = previous_ns.get(phase).copied().unwrap_or_default();
            previous_ns.insert(phase, rounded);
            assert_eq!(
                interval["interval_ns"].as_i64().unwrap(),
                rounded - previous,
                "case {:?} phase {phase}: interval_ns must be the cumulative-rounding delta",
                case["strategy"]
            );
        }
    }
}
