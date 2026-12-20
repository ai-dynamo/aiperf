// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `EvalRunEventV2` into the TUI's evaluation events.
//!
//! The wire-side counterpart of [`super::translate::Translator`]: it folds the
//! protocol-v2 eval envelope (`aiperf_eval::model::wire::eval_run::event`) into
//! the same [`EvalEvent`] stream the private suite-live channel produces, so
//! the terminal renderer and the `--web` viewer can be fed from the wire
//! instead of the in-process channel.
//!
//! It reproduces the private translator's **view** rules, which are not all
//! facts of the wire:
//!
//! - a replayed `trial_started` is buffered, not shown: a committed start
//!   without a terminal is an interrupted trial the pass reruns, so the view
//!   shows the start only when its terminal arrives. A live start is shown at
//!   once.
//! - a fact naming a trial the plan does not hold is dropped, never shown.
//! - `progress` carries no view fact: the page derives its own counts
//!   from the ordered events, so the reducer consumes the frame and emits
//!   nothing. A consumer that wants the journal's own reduced counters
//!   (`--api-port`, the browser projection) reads that frame directly.
//!
//! The reducer holds no authority: it cannot append a journal record, admit an
//! trial or manufacture completion, and every fact it renders came from a
//! frame the producer already admitted against the journal.
//!
//! [`consume`] is the production loop over the local transport: it decodes
//! each frame, reduces it, and hands the page's events on in frame order. A
//! frame it cannot decode is an observation loss that stops nothing.

use std::collections::BTreeMap;
use std::time::Duration;

use crate::tui::eval::model::{
    Activity, Budget, EvalEvent, EvalPlan, ImageProgress, PrepPhase, RepetitionPlanRow, Retry,
    SourcesProgress, TrialEnd, TrialRowLocation, TrialStart,
};
use aiperf_eval::model::wire::eval_run::event::{
    EvalRunEventV2, EvalRunPrepPhaseV2, decode_eval_run_event,
};
use aiperf_eval::model::wire::retry::RetryCause;
use aiperf_eval::model::wire::trial::identity::RepetitionKey;
use aiperf_eval::model::wire::trial::identity::TrialKey;
use aiperf_eval::runs::scheduler::frame_channel::FrameReceiver;

use super::translate::{label, outcome, stage};

/// The transport's consumer: decode each frame, reduce it, and hand the
/// view's events to `emit` in frame order.
///
/// A frame that does not decode is an observation loss, logged and dropped —
/// the producer already refused to emit anything it could not encode, so a
/// frame that fails here is a transport fault, never a suite failure, and it
/// never stops the frames behind it.
pub(crate) fn consume(receiver: FrameReceiver, mut emit: impl FnMut(EvalEvent)) {
    let mut reducer = WireReducer::default();
    while let Some(frame) = receiver.recv() {
        match decode_eval_run_event(frame.as_bytes()) {
            Ok(event) => {
                for event in reducer.apply(&event) {
                    emit(event);
                }
            }
            Err(error) => {
                tracing::debug!(%error, "dropping an eval run frame the consumer cannot decode");
            }
        }
    }
    let dropped = receiver.dropped_count();
    if dropped > 0 {
        tracing::debug!(
            dropped,
            "the eval observation transport dropped frames the consumer could not keep up with"
        );
    }
}

/// The page's step for a preparation phase.
const fn prep_phase(phase: EvalRunPrepPhaseV2) -> PrepPhase {
    match phase {
        EvalRunPrepPhaseV2::Resolve => PrepPhase::Resolve,
        EvalRunPrepPhaseV2::Sources => PrepPhase::Sources,
        EvalRunPrepPhaseV2::Preflight => PrepPhase::Preflight,
        EvalRunPrepPhaseV2::Images => PrepPhase::Images,
        EvalRunPrepPhaseV2::Eligibility => PrepPhase::Eligibility,
        EvalRunPrepPhaseV2::Trials => PrepPhase::Trials,
        EvalRunPrepPhaseV2::Report => PrepPhase::Report,
    }
}

/// Stateful reduction of one eval run pass's wire frames.
#[derive(Debug, Default)]
pub(crate) struct WireReducer {
    trials: BTreeMap<RepetitionKey, usize>,
    profiles: Vec<String>,
    /// Replayed starts awaiting their terminal, with their verify-only flag.
    pending_replayed_starts: BTreeMap<TrialKey, bool>,
}

impl WireReducer {
    /// Fold one wire frame into the view's events.
    #[must_use]
    pub(crate) fn apply(&mut self, event: &EvalRunEventV2) -> Vec<EvalEvent> {
        match event {
            EvalRunEventV2::Plan(plan) => {
                self.trials.clear();
                self.profiles = plan.profiles.clone();
                self.pending_replayed_starts.clear();
                let specs = plan
                    .repetitions
                    .iter()
                    .enumerate()
                    .map(|(index, trial)| {
                        self.trials.insert(trial.clone(), index);
                        RepetitionPlanRow {
                            task: trial.task_id.clone(),
                            profile: self.profile_index(&trial.endpoint_profile_id).unwrap_or(0),
                            repetition: trial.repetition_index,
                        }
                    })
                    .collect();
                let mut events = Vec::new();
                if let Some(subtitle) = &plan.subtitle {
                    events.push(EvalEvent::Subtitle(subtitle.clone()));
                }
                events.push(EvalEvent::Plan(EvalPlan {
                    profiles: self.profiles.clone(),
                    repetitions: specs,
                    concurrency: plan.concurrency as usize,
                    is_regrade: plan.is_regrade,
                }));
                events
            }
            // The page derives its own counts from the ordered events, so the
            // journal's reduced aggregate is not a view fact here.
            EvalRunEventV2::Progress(_) => Vec::new(),
            // The terminal page renders none of these: the private
            // translator's `journal` mapping emits nothing for the same
            // records (the generation's identity, the durable seal and the
            // unprojected records are the browser projection's facts), and a
            // per-call settled fact is the web projection's — the page's
            // per-trial activity comes from the cumulative
            // `trial_activity` sample.
            EvalRunEventV2::GenerationOpened(_)
            | EvalRunEventV2::AgentStageSealed(_)
            | EvalRunEventV2::TrialCall(_)
            | EvalRunEventV2::LifecycleRecordUnprojected(_) => Vec::new(),
            EvalRunEventV2::Phase(phase) => vec![EvalEvent::Phase(prep_phase(phase.phase))],
            EvalRunEventV2::SourcesProgress(sources) => vec![EvalEvent::Sources(SourcesProgress {
                completed: sources.completed as usize,
                total: sources.total as usize,
            })],
            EvalRunEventV2::ImagesProgress(images) => vec![EvalEvent::Images(ImageProgress {
                settled: images.settled as usize,
                reused: images.reused as usize,
                failed: images.failed as usize,
                total: images.total as usize,
            })],
            EvalRunEventV2::TrialStarted(started) => {
                if started.is_replayed {
                    // Buffered until its terminal proves the trial was not
                    // interrupted; an interrupted replay stays pending.
                    self.pending_replayed_starts
                        .insert(started.trial.clone(), started.is_verify_only);
                    return Vec::new();
                }
                self.at(&started.trial)
                    .map(|at| {
                        EvalEvent::Started(TrialStart {
                            at,
                            is_verify_only: started.is_verify_only,
                            is_replayed: false,
                        })
                    })
                    .into_iter()
                    .collect()
            }
            EvalRunEventV2::TrialStage(observed) => self
                .at(&observed.trial)
                .map(|at| EvalEvent::Stage(at, stage(observed.stage)))
                .into_iter()
                .collect(),
            EvalRunEventV2::TrialBudget(observed) => self
                .at(&observed.trial)
                .map(|at| {
                    EvalEvent::Budget(
                        at,
                        Budget {
                            model_calls: observed.model_calls,
                            // The same conversion the private channel makes,
                            // so both paths agree to the last bit.
                            wall_s: observed
                                .wall_time_ns
                                .map(|wall| Duration::from_nanos(wall).as_secs_f64()),
                        },
                    )
                })
                .into_iter()
                .collect(),
            EvalRunEventV2::TrialActivity(observed) => self
                .at(&observed.trial)
                .map(|at| {
                    EvalEvent::Activity(
                        at,
                        Activity {
                            calls: observed.calls,
                            failed_calls: observed.failed_calls,
                            input_tokens: observed.input_tokens,
                            output_tokens: observed.output_tokens,
                            last_latency_s: observed
                                .last_latency_ns
                                .map(|latency| Duration::from_nanos(latency).as_secs_f64()),
                        },
                    )
                })
                .into_iter()
                .collect(),
            EvalRunEventV2::TrialFinished(finished) => {
                let Some(at) = self.at(&finished.trial) else {
                    self.pending_replayed_starts.remove(&finished.trial);
                    return Vec::new();
                };
                let mut events = Vec::new();
                if let Some(is_verify_only) = self.pending_replayed_starts.remove(&finished.trial) {
                    events.push(EvalEvent::Started(TrialStart {
                        at,
                        is_verify_only,
                        is_replayed: true,
                    }));
                }
                events.push(EvalEvent::Finished(TrialEnd {
                    at,
                    outcome: outcome(&finished.classification),
                    reward: finished.reward,
                    stop: finished.stop.as_ref().map(label),
                    is_replayed: finished.is_replayed,
                }));
                events
            }
            EvalRunEventV2::TrialRetry(retry) => self
                .at(&retry.trial)
                .map(|at| {
                    EvalEvent::Retry(Retry {
                        at,
                        cause: match retry.cause {
                            RetryCause::Infrastructure { cause } => label(&cause),
                            RetryCause::Provider { class } => label(&class),
                        },
                        is_verify_only: retry.is_verify_only,
                    })
                })
                .into_iter()
                .collect(),
            EvalRunEventV2::ProfileAborted(aborted) => self
                .profile_index(&aborted.endpoint_profile_id)
                .map(|profile| EvalEvent::ProfileAborted {
                    profile,
                    reason: label(&aborted.class),
                })
                .into_iter()
                .collect(),
            EvalRunEventV2::AdmissionPaused(paused) => {
                vec![EvalEvent::AdmissionPaused(paused.is_paused)]
            }
            EvalRunEventV2::Closed(closed) => vec![EvalEvent::Closed {
                is_complete: closed.is_complete,
            }],
            EvalRunEventV2::ObservationUnavailable(unavailable) => {
                vec![EvalEvent::Unavailable(unavailable.reason.clone())]
            }
        }
    }

    fn at(&self, key: &TrialKey) -> Option<TrialRowLocation> {
        Some(TrialRowLocation {
            repetition_row_index: *self.trials.get(&key.repetition)?,
            trial_index: key.trial_index,
        })
    }

    fn profile_index(&self, profile: &str) -> Option<usize> {
        self.profiles.iter().position(|p| p == profile)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::eval::state::EvalState;
    use aiperf_core::model::agent::stop::AgentStopReason;
    use aiperf_core::model::agent::stop::InfrastructureCause;
    use aiperf_eval::model::report::classification::TrialClassification;
    use aiperf_eval::model::report::vocabulary::Authority;
    use aiperf_eval::model::wire::eval_run::event::decode_eval_run_event;
    use aiperf_eval::model::wire::journal::EvalJournalEvent;
    use aiperf_eval::model::wire::journal::JOURNAL_SCHEMA;
    use aiperf_eval::model::wire::retry::RetryCause;
    use aiperf_eval::model::wire::trial::identity::RunRelativePath;
    use aiperf_eval::model::wire::trial::stage::TrialStage;
    use aiperf_eval::runs::journal::EvalJournalRecord;
    use aiperf_eval::runs::scheduler::frame_channel::{FRAME_CHANNEL_CAPACITY, FrameChannel};
    use aiperf_eval::runs::scheduler::live::{
        EvalRunLive, ModelCallObservation, TrialBudgetObservation,
    };
    use aiperf_eval::runs::scheduler::observe_v2::{EvalRunEventProducer, EvalRunEventSink};
    use aiperf_eval::runs::scheduler::progress::EvalRunProgress;
    use std::sync::{Arc, Mutex};

    use super::super::translate::Translator;

    const RUN: &str = "run-abc";
    const SUBTITLE: &str = "swebench-verified · gpt-x · aiperf-shell";

    /// A sink that keeps every frame it is handed.
    #[derive(Default)]
    struct Frames(Mutex<Vec<String>>);

    impl Frames {
        fn frames(&self) -> Vec<String> {
            self.0.lock().expect("frames").clone()
        }
    }

    impl EvalRunEventSink for Frames {
        fn emit(
            &self,
            frame: String,
            _class: aiperf_eval::runs::scheduler::observe_v2::EvalRunDropClass,
        ) {
            self.0.lock().expect("frames").push(frame);
        }

        fn note_dropped(
            &self,
            _class: aiperf_eval::runs::scheduler::observe_v2::EvalRunDropClass,
            _reason: aiperf_eval::runs::scheduler::observe_v2::EvalRunDropReason,
        ) {
        }
    }

    /// One step of a scripted pass, driven identically through both channels.
    /// The journal event rides inline: a scripted step is built once per
    /// test, never queued, so boxing buys nothing here.
    #[allow(clippy::large_enum_variant)]
    #[derive(Clone)]
    enum Step {
        Append(u64, EvalJournalEvent),
        Phase(PrepPhase),
        Sources(usize, usize),
        Images(usize, usize, usize, usize),
        Stage(TrialKey, TrialStage),
        Budget(TrialKey, TrialBudgetObservation),
        Call(TrialKey, ModelCallObservation),
        Admission(bool),
    }

    fn repetition(task: &str) -> RepetitionKey {
        RepetitionKey {
            endpoint_profile_id: "p".to_owned(),
            task_id: task.to_owned(),
            repetition_index: 0,
        }
    }

    fn key(task: &str, index: u32) -> TrialKey {
        TrialKey {
            repetition: repetition(task),
            trial_index: index,
        }
    }

    fn record(seq: u64, event: EvalJournalEvent) -> EvalJournalRecord {
        EvalJournalRecord {
            seq,
            at_ns: 0,
            event,
        }
    }

    fn opened(generation: u32) -> EvalJournalEvent {
        EvalJournalEvent::Opened {
            schema: JOURNAL_SCHEMA.to_owned(),
            generation,
            plan_digest: "d".repeat(64),
            comparability_key: "c".repeat(64),
            aiperf: "fixture".to_owned(),
        }
    }

    fn started(task: &str, index: u32, verify_only: bool) -> EvalJournalEvent {
        EvalJournalEvent::TrialStarted {
            key: key(task, index),
            verify_only,
        }
    }

    fn finished(
        task: &str,
        index: u32,
        classification: TrialClassification,
        stop: Option<AgentStopReason>,
    ) -> EvalJournalEvent {
        EvalJournalEvent::TrialFinished {
            key: key(task, index),
            classification,
            reward: matches!(
                classification,
                TrialClassification::Scored { passed: true, .. }
            )
            .then_some(1.0),
            record: RunRelativePath::new("trials/p/t/verification.json").expect("safe"),
            trajectory_sha256: None,
            stop,
            frozen_patch: false,
            session_retire_errors: 0,
        }
    }

    fn scored(passed: bool) -> TrialClassification {
        TrialClassification::Scored {
            passed,
            authority: Authority::AiperfVerified,
        }
    }

    /// The pass's committed prefix: opened, one trial started and finished.
    fn prefix() -> Vec<EvalJournalRecord> {
        vec![
            record(0, opened(0)),
            record(1, started("alpha", 0, false)),
            record(
                2,
                finished("alpha", 0, scored(true), Some(AgentStopReason::Submitted)),
            ),
        ]
    }

    /// The steps every scripted pass runs: journal appends interleaved with the
    /// live and preparation observations the presenter makes.
    fn script() -> Vec<Step> {
        vec![
            Step::Phase(PrepPhase::Resolve),
            Step::Phase(PrepPhase::Sources),
            Step::Sources(3, 12),
            Step::Phase(PrepPhase::Images),
            Step::Images(9, 6, 1, 12),
            Step::Phase(PrepPhase::Trials),
            Step::Append(3, started("beta", 0, false)),
            Step::Stage(key("beta", 0), TrialStage::Provision),
            Step::Stage(key("beta", 0), TrialStage::Agent),
            Step::Budget(
                key("beta", 0),
                TrialBudgetObservation {
                    model_calls: Some(200),
                    wall_time: Some(Duration::from_secs(1800)),
                },
            ),
            Step::Call(
                key("beta", 0),
                ModelCallObservation {
                    is_issued: true,
                    is_completed: true,
                    latency: Some(Duration::from_millis(1500)),
                    time_to_first_token: Some(Duration::from_millis(200)),
                    prompt_tokens: 100,
                    cached_prompt_tokens: 0,
                    completion_tokens: 10,
                },
            ),
            // A call settled before issue never reached the endpoint.
            Step::Call(key("beta", 0), ModelCallObservation::default()),
            Step::Call(
                key("beta", 0),
                ModelCallObservation {
                    is_issued: true,
                    ..ModelCallObservation::default()
                },
            ),
            // A trial the plan does not hold is never presented.
            Step::Stage(key("gamma", 0), TrialStage::Agent),
            Step::Admission(true),
            Step::Admission(false),
            Step::Append(
                4,
                finished(
                    "beta",
                    0,
                    TrialClassification::InfrastructureFailed {
                        cause: InfrastructureCause::ContainerLost,
                        trials: 1,
                    },
                    None,
                ),
            ),
            Step::Append(
                5,
                EvalJournalEvent::TrialRetry {
                    key: key("beta", 0),
                    cause: RetryCause::Infrastructure {
                        cause: InfrastructureCause::ContainerLost,
                    },
                    verify_only: true,
                },
            ),
            Step::Append(6, started("beta", 0, true)),
            Step::Append(
                7,
                finished("beta", 0, scored(true), Some(AgentStopReason::Submitted)),
            ),
            Step::Append(8, EvalJournalEvent::Closed { complete: true }),
        ]
    }

    /// Fold a stream into the page's state at one fixed monotonic instant, so
    /// two streams are comparable without a clock.
    fn state_of(events: &[EvalEvent]) -> EvalState {
        let mut state = EvalState::new(0.0);
        for event in events {
            state.apply(event.clone(), 1.0);
        }
        state
    }

    /// The private channel: the in-process translator the dashboard uses today.
    fn private_stream(steps: &[Step]) -> Vec<EvalEvent> {
        let trials = vec![repetition("alpha"), repetition("beta")];
        let mut translator = Translator::default();
        let mut events = vec![EvalEvent::Subtitle(SUBTITLE.to_owned())];
        events.extend(translator.replay(&trials, 2, &[], &prefix()));
        for step in steps {
            match step {
                Step::Append(seq, event) => events.extend(translator.appended(*seq, event)),
                Step::Phase(phase) => events.push(EvalEvent::Phase(*phase)),
                Step::Sources(completed, total) => {
                    events.push(EvalEvent::Sources(SourcesProgress {
                        completed: *completed,
                        total: *total,
                    }))
                }
                Step::Images(settled, reused, failed, total) => {
                    events.push(EvalEvent::Images(ImageProgress {
                        settled: *settled,
                        reused: *reused,
                        failed: *failed,
                        total: *total,
                    }));
                }
                Step::Stage(key, stage) => events.extend(translator.stage(key, *stage)),
                Step::Budget(key, budget) => events.extend(translator.budget(key, *budget)),
                Step::Call(key, call) => events.extend(translator.model_call(key, *call)),
                Step::Admission(is_paused) => events.push(EvalEvent::AdmissionPaused(*is_paused)),
            }
        }
        events
    }

    /// The wire channel: the producer's frames, carried by the real bounded
    /// in-process transport, decoded and reduced.
    ///
    /// The transport is not a stand-in: the equivalence below is only
    /// meaningful over the channel production uses, and the assertion that it
    /// dropped nothing keeps the comparison from being satisfied by loss.
    fn wire_stream(steps: &[Step]) -> Vec<EvalEvent> {
        let trials = vec![repetition("alpha"), repetition("beta")];
        let (channel, receiver) = FrameChannel::new(FRAME_CHANNEL_CAPACITY);
        let producer =
            EvalRunEventProducer::new(Arc::new(channel), RUN.to_owned(), Some(SUBTITLE.to_owned()));
        producer.replay(&trials, 2, &[], &prefix());
        for step in steps {
            match step {
                Step::Append(seq, event) => producer.appended(*seq, event.clone()),
                Step::Phase(phase) => producer.phase(prep_phase_of(*phase)),
                Step::Sources(completed, total) => {
                    producer.sources(*completed as u32, *total as u32);
                }
                Step::Images(settled, reused, failed, total) => producer.images(
                    *settled as u32,
                    *reused as u32,
                    *failed as u32,
                    *total as u32,
                ),
                Step::Stage(key, stage) => producer.stage(key, *stage),
                Step::Budget(key, budget) => producer.budget(key, *budget),
                Step::Call(key, call) => producer.model_call(key, *call),
                Step::Admission(is_paused) => producer.admission_paused(*is_paused),
            }
        }
        // The producer is the channel's only producer end: dropping it ends
        // the stream, exactly as the dashboard's consumer thread sees it end.
        drop(producer);
        let mut reducer = WireReducer::default();
        let mut events = Vec::new();
        while let Some(frame) = receiver.recv() {
            let event = decode_eval_run_event(frame.as_bytes()).expect("every frame decodes");
            events.extend(reducer.apply(&event));
        }
        assert_eq!(
            receiver.drop_counts(),
            aiperf_eval::runs::scheduler::frame_channel::FrameDropCounts {
                committed: 0,
                provisional: 1,
                full: 0,
                disconnected: 0,
                refused: 1,
                oversized: 0,
            },
            "the only scripted loss is the unplanned trial's stage frame, \
             refused by the journal authority and counted at the producer"
        );
        events
    }

    /// The wire phase for a page step (the reverse of [`prep_phase`]).
    const fn prep_phase_of(phase: PrepPhase) -> EvalRunPrepPhaseV2 {
        match phase {
            PrepPhase::Resolve => EvalRunPrepPhaseV2::Resolve,
            PrepPhase::Sources => EvalRunPrepPhaseV2::Sources,
            PrepPhase::Preflight => EvalRunPrepPhaseV2::Preflight,
            PrepPhase::Images => EvalRunPrepPhaseV2::Images,
            PrepPhase::Eligibility => EvalRunPrepPhaseV2::Eligibility,
            PrepPhase::Trials => EvalRunPrepPhaseV2::Trials,
            PrepPhase::Report => EvalRunPrepPhaseV2::Report,
        }
    }

    /// The migration's point: for one run, the wire-fed view and the
    /// privately-fed view are the same view.
    #[test]
    fn a_wire_fed_view_matches_a_privately_fed_view_for_the_same_run() {
        let steps = script();
        let private = private_stream(&steps);
        let wire = wire_stream(&steps);
        assert_eq!(
            wire, private,
            "the wire channel must reproduce the private channel's events"
        );
        assert_eq!(
            state_of(&wire),
            state_of(&private),
            "the two channels must leave the page in the same state"
        );
        // The comparison is not vacuous: the script exercises every kind.
        assert!(private.iter().any(|e| matches!(e, EvalEvent::Plan(_))));
        assert!(
            private
                .iter()
                .any(|e| matches!(e, EvalEvent::Closed { .. }))
        );
        assert!(private.iter().any(|e| matches!(e, EvalEvent::Activity(..))));
        assert!(private.iter().any(|e| matches!(e, EvalEvent::Retry(..))));
    }

    #[test]
    fn the_reducer_buffers_a_replayed_start_until_its_terminal_arrives() {
        let trials = vec![repetition("alpha"), repetition("beta")];
        let sink = Arc::new(Frames::default());
        let producer = EvalRunEventProducer::new(sink.clone(), RUN.to_owned(), None);
        // A committed start whose terminal never landed: the pass reruns it,
        // so the view stays pending rather than showing a live trial.
        producer.replay(
            &trials,
            1,
            &[],
            &[record(0, opened(0)), record(1, started("alpha", 0, false))],
        );
        let mut reducer = WireReducer::default();
        let events: Vec<_> = sink
            .frames()
            .iter()
            .flat_map(|frame| {
                let event = decode_eval_run_event(frame.as_bytes()).expect("decodes");
                reducer.apply(&event)
            })
            .collect();
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, EvalEvent::Started(_))),
            "an interrupted replay's start is not presented: {events:?}"
        );
        assert_eq!(
            events,
            vec![EvalEvent::Plan(EvalPlan {
                profiles: vec!["p".to_owned()],
                repetitions: vec![
                    RepetitionPlanRow {
                        task: "alpha".to_owned(),
                        profile: 0,
                        repetition: 0
                    },
                    RepetitionPlanRow {
                        task: "beta".to_owned(),
                        profile: 0,
                        repetition: 0
                    },
                ],
                concurrency: 1,
                is_regrade: false,
            }),]
        );
    }

    #[test]
    fn the_reducer_ignores_a_fact_naming_a_trial_the_plan_does_not_hold() {
        let trials = vec![repetition("alpha")];
        let sink = Arc::new(Frames::default());
        let producer = EvalRunEventProducer::new(sink.clone(), RUN.to_owned(), None);
        producer.replay(&trials, 1, &[], &[record(0, opened(0))]);
        producer.stage(&key("gamma", 0), TrialStage::Agent);
        let mut reducer = WireReducer::default();
        let events: Vec<_> = sink
            .frames()
            .iter()
            .flat_map(|frame| {
                let event = decode_eval_run_event(frame.as_bytes()).expect("decodes");
                reducer.apply(&event)
            })
            .collect();
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, EvalEvent::Stage(..))),
            "{events:?}"
        );
    }

    /// The production consumer loop, over the real transport: a frame it
    /// cannot decode is dropped as observation loss and the frames behind it
    /// still reach the page.
    #[test]
    fn the_consumer_drops_a_frame_it_cannot_decode_and_keeps_the_page_going() {
        let trials = vec![repetition("alpha")];
        let (channel, receiver) = FrameChannel::new(FRAME_CHANNEL_CAPACITY);
        let sink: Arc<dyn EvalRunEventSink> = Arc::new(channel);
        let producer = EvalRunEventProducer::new(Arc::clone(&sink), RUN.to_owned(), None);
        producer.replay(&trials, 1, &[], &prefix());
        // A frame no producer could have written: the transport carries
        // bytes, and the consumer must not trust them.
        sink.emit(
            "{\"protocol_version\":2,\"event\":\"invented\"}".to_owned(),
            aiperf_eval::runs::scheduler::observe_v2::EvalRunDropClass::Provisional,
        );
        producer.appended(3, EvalJournalEvent::Closed { complete: true });

        drop(producer);
        drop(sink);
        let mut events = Vec::new();
        consume(receiver, |event| events.push(event));
        assert!(
            events
                .iter()
                .any(|event| matches!(event, EvalEvent::Plan(_)))
        );
        assert!(
            events
                .iter()
                .any(|event| matches!(event, EvalEvent::Finished(_)))
        );
        assert!(
            events
                .iter()
                .any(|event| matches!(event, EvalEvent::Closed { .. }))
        );
    }
}
