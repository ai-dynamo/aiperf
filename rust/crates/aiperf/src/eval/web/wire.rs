// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `EvalRunEventV2` into the `aiperf.eval.observe/1` envelope drafts the web
//! projector consumes.
//!
//! The wire-side counterpart of the suite's private observation adapter
//! ([`aiperf_eval::runs::scheduler::observe::ObservationAdapter`]): it folds the
//! protocol-v2 eval envelope (`aiperf_eval::model::wire::eval_run::event`) into
//! the same [`EnvelopeDraft`] stream the adapter produces, so the `--web`
//! viewer is fed from the wire — producer, bounded frame transport, this
//! reducer — instead of the private callback channel. The
//! journal re-reads behind repair and the retained `eval view` replay keep
//! the adapter: they translate the *validated journal* itself (every
//! generation), not the live observation window the producer admits.
//!
//! The reduction reproduces the adapter's envelope conventions field for
//! field, so a wire-fed projection equals a privately-fed one:
//!
//! - the membership seed (`plan`) is `MembershipSeeded` at entity
//!   revision 0 with no journal position, exactly as the adapter's replay
//!   seeds it. The plan's subtitle/profile-label presentation is the
//!   terminal page's; the observe projection has no slot for it.
//! - a journal-derived kind becomes its committed payload under
//!   `Authority::CommittedLifecycle`, entity revision = the journal position
//!   it names, `journal = (generation, journal_seq)`. A journal-derived
//!   frame without its position is malformed (the decoder refuses it); here
//!   it degrades to a typed coverage gap, never an invented position.
//! - a provisional kind becomes its live payload under
//!   `Authority::ProvisionalObservation`, with the next global live revision
//!   — the adapter's own convention (the contract requires per-entity
//!   monotonicity; a global counter's per-entity subsequence is monotone,
//!   and per-call facts dedupe by it). The wire `revision` orders the wire
//!   stream only; it is not the observe entity revision.
//! - `progress`, `phase`, `sources_progress`, `images_progress`
//!   and `trial_activity` reduce to nothing: the observe/1 projection owns
//!   no payload for them (its aggregates derive from the committed
//!   envelopes, and its live model-call fact is the per-call
//!   `ModelCallSettled` carried by `trial_call`; the cumulative sample is
//!   the terminal page's). Consuming without emitting is the mapping, not a
//!   loss.
//! - `observation_unavailable` has no envelope payload either; it is the
//!   observer's own distrust notice, so it surfaces as a typed coverage gap
//!   the drain records on the projection (and frames to subscribers).
//!
//! `observed_at_ns` is the documented unstamped sentinel `0` throughout: the
//! serving edge stamps receipt time. The reducer holds no authority: it
//! cannot append a journal record, admit a trial or manufacture
//! completion, and every committed fact it emits came from a frame the
//! producer already admitted against the journal.

use aiperf_eval::model::observe::authority::Authority;
use aiperf_eval::model::observe::capability::{ReasonCode, TypedReason};
use aiperf_eval::model::observe::envelope::EnvelopeDraft;
use aiperf_eval::model::observe::identity::{
    EntityId, EntityRevision, JournalPosition, ObservationEpoch,
};
use aiperf_eval::model::observe::payload::{ObservationPayload, SettledUsage};
use aiperf_eval::model::observe::snapshot::GapNotice;
use aiperf_eval::model::wire::eval_run::event::EvalRunEventV2;

/// What one wire frame reduces to: drafts to queue, in order, plus the
/// coverage signals the frame carries that have no envelope payload.
#[derive(Debug, Default)]
pub(crate) struct WebWireReduction {
    /// The frame's observation drafts, in emission order (a frame maps to at
    /// most one draft today).
    pub(crate) drafts: Vec<EnvelopeDraft>,
    /// Typed gaps to record on the projection (the observer's own
    /// unavailable notice, and any malformed committed frame that should
    /// have been refused at decode).
    pub(crate) gaps: Vec<GapNotice>,
}

/// Stateful reduction of one run's wire frames into observe envelope drafts.
///
/// One reducer serves one run's observation epoch; the only state is the
/// global live-revision counter, mirroring the adapter's.
#[derive(Debug)]
pub(crate) struct WebWireReducer {
    epoch: ObservationEpoch,
    /// The next provisional entity revision (one global counter; see the
    /// module documentation).
    live_revision: u64,
}

impl WebWireReducer {
    /// A reducer emitting drafts for the server's observation epoch.
    pub(crate) fn new(epoch: ObservationEpoch) -> Self {
        Self {
            epoch,
            live_revision: 0,
        }
    }

    /// Fold one wire frame into drafts and coverage gaps.
    pub(crate) fn apply(&mut self, event: &EvalRunEventV2) -> WebWireReduction {
        let mut reduction = WebWireReduction::default();
        match event {
            EvalRunEventV2::Plan(plan) => {
                // The resolved membership is seeded, never inferred from rows
                // that arrive later; it is synthesized from the plan rather
                // than journaled, so it carries no journal position — the
                // adapter's replay seeds it identically.
                reduction.drafts.push(EnvelopeDraft {
                    run_id: plan.eval_run_id.clone(),
                    observation_epoch: self.epoch,
                    entity_id: EntityId::Run,
                    entity_revision: EntityRevision(0),
                    authority: Authority::CommittedLifecycle,
                    observed_at_ns: 0,
                    producer: None,
                    journal: None,
                    payload: ObservationPayload::MembershipSeeded {
                        repetitions: plan.repetitions.clone(),
                        concurrency: plan.concurrency,
                    },
                });
            }
            EvalRunEventV2::GenerationOpened(opened) => {
                self.committed(
                    event,
                    EntityId::Run,
                    ObservationPayload::GenerationOpened {
                        generation: opened.generation,
                        plan_digest: opened.plan_digest.clone(),
                        comparability_key: opened.comparability_key.clone(),
                        aiperf: opened.aiperf.clone(),
                    },
                    &mut reduction,
                );
            }
            // The projection derives its aggregates from the committed
            // envelopes and owns no phase/source/image or cumulative-activity
            // payloads; the private feed never carries them either.
            EvalRunEventV2::Progress(_)
            | EvalRunEventV2::Phase(_)
            | EvalRunEventV2::SourcesProgress(_)
            | EvalRunEventV2::ImagesProgress(_)
            | EvalRunEventV2::TrialActivity(_) => {}
            EvalRunEventV2::TrialStarted(started) => {
                self.committed(
                    event,
                    EntityId::Trial {
                        trial: started.trial.clone(),
                    },
                    ObservationPayload::TrialStarted {
                        verify_only: started.is_verify_only,
                    },
                    &mut reduction,
                );
            }
            EvalRunEventV2::AgentStageSealed(sealed) => {
                self.committed(
                    event,
                    EntityId::Trial {
                        trial: sealed.trial.clone(),
                    },
                    ObservationPayload::AgentStageSealed {
                        trajectory_sha256: sealed.trajectory_sha256.clone(),
                    },
                    &mut reduction,
                );
            }
            EvalRunEventV2::TrialStage(observed) => {
                reduction.drafts.push(self.live(
                    event,
                    EntityId::Trial {
                        trial: observed.trial.clone(),
                    },
                    ObservationPayload::TrialStageChanged {
                        stage: observed.stage,
                    },
                ));
            }
            EvalRunEventV2::TrialBudget(observed) => {
                reduction.drafts.push(self.live(
                    event,
                    EntityId::Trial {
                        trial: observed.trial.clone(),
                    },
                    ObservationPayload::TrialBudgetKnown {
                        model_calls: observed.model_calls,
                        wall_time_ns: observed.wall_time_ns,
                    },
                ));
            }
            EvalRunEventV2::TrialCall(call) => {
                reduction.drafts.push(self.live(
                    event,
                    EntityId::Trial {
                        trial: call.trial.clone(),
                    },
                    ObservationPayload::ModelCallSettled {
                        is_issued: call.is_issued,
                        is_completed: call.is_completed,
                        latency_ns: call.latency_ns,
                        time_to_first_token_ns: call.time_to_first_token_ns,
                        usage: call.usage.map(|usage| SettledUsage {
                            prompt_tokens: usage.prompt_tokens,
                            cached_prompt_tokens: usage.cached_prompt_tokens,
                            completion_tokens: usage.completion_tokens,
                        }),
                        // The trial-level observation carries no
                        // request-plane join key; the per-call entity owns
                        // it — the same absence the private adapter emits.
                        record_uuid: None,
                    },
                ));
            }
            EvalRunEventV2::TrialFinished(finished) => {
                self.committed(
                    event,
                    EntityId::Trial {
                        trial: finished.trial.clone(),
                    },
                    ObservationPayload::TrialFinished {
                        classification: finished.classification,
                        reward: finished.reward,
                        record: finished.record.clone(),
                        trajectory_sha256: finished.trajectory_sha256.clone(),
                        stop: finished.stop,
                        frozen_patch: finished.frozen_patch,
                        session_retire_errors: finished.session_retire_errors,
                    },
                    &mut reduction,
                );
            }
            EvalRunEventV2::TrialRetry(retry) => {
                self.committed(
                    event,
                    EntityId::Trial {
                        trial: retry.trial.clone(),
                    },
                    ObservationPayload::TrialRetry {
                        cause: retry.cause.into(),
                        verify_only: retry.is_verify_only,
                    },
                    &mut reduction,
                );
            }
            EvalRunEventV2::ProfileAborted(aborted) => {
                self.committed(
                    event,
                    EntityId::Profile {
                        endpoint_profile_id: aborted.endpoint_profile_id.clone(),
                    },
                    ObservationPayload::ProfileAborted {
                        class: aborted.class,
                    },
                    &mut reduction,
                );
            }
            EvalRunEventV2::AdmissionPaused(paused) => {
                // The trait carries no pause reason; none is invented — the
                // same absence the private adapter emits. The generation tag
                // is the producer's causality: it is what lets the reducer
                // order a retained pause against a journal-repair-replayed
                // generation open.
                reduction.drafts.push(self.live(
                    event,
                    EntityId::Run,
                    ObservationPayload::AdmissionPaused {
                        is_paused: paused.is_paused,
                        reason: None,
                        generation: paused.generation,
                    },
                ));
            }
            EvalRunEventV2::Closed(closed) => {
                self.committed(
                    event,
                    EntityId::Run,
                    ObservationPayload::GenerationClosed {
                        complete: closed.is_complete,
                    },
                    &mut reduction,
                );
            }
            EvalRunEventV2::LifecycleRecordUnprojected(record) => {
                // The committed record keeps its journal position and
                // committed authority; the run entity is the only honest
                // attribution for a record this projection does not read.
                self.committed(
                    event,
                    EntityId::Run,
                    ObservationPayload::LifecycleRecordUnprojected {
                        record_kind: record.record_kind.clone(),
                    },
                    &mut reduction,
                );
            }
            EvalRunEventV2::ObservationUnavailable(unavailable) => {
                reduction.gaps.push(GapNotice::CoverageDegraded {
                    entity: None,
                    reason: TypedReason::new(ReasonCode::Other, Some(unavailable.reason.as_str())),
                });
            }
        }
        reduction
    }

    /// One committed-lifecycle draft for a journal-derived frame: entity
    /// revision and journal position from the named journal position, which
    /// the frame's own decode already enforced. A journal-derived frame
    /// without its position is malformed — it degrades to a typed coverage
    /// gap here rather than an invented position.
    fn committed(
        &self,
        event: &EvalRunEventV2,
        entity_id: EntityId,
        payload: ObservationPayload,
        reduction: &mut WebWireReduction,
    ) {
        let Some(journal_seq) = event.journal_seq() else {
            reduction.gaps.push(GapNotice::CoverageDegraded {
                entity: None,
                reason: TypedReason::new(
                    ReasonCode::Other,
                    Some("a journal-derived wire frame named no journal position"),
                ),
            });
            return;
        };
        reduction.drafts.push(EnvelopeDraft {
            run_id: event.eval_run_id().to_owned(),
            observation_epoch: self.epoch,
            entity_id,
            entity_revision: EntityRevision(journal_seq),
            authority: Authority::CommittedLifecycle,
            observed_at_ns: 0,
            producer: None,
            journal: Some(JournalPosition {
                generation: event.generation(),
                seq: journal_seq,
            }),
            payload,
        });
    }

    /// One provisional draft for a live frame, with the next global live
    /// revision.
    fn live(
        &mut self,
        event: &EvalRunEventV2,
        entity_id: EntityId,
        payload: ObservationPayload,
    ) -> EnvelopeDraft {
        let revision = EntityRevision(self.live_revision);
        self.live_revision += 1;
        EnvelopeDraft {
            run_id: event.eval_run_id().to_owned(),
            observation_epoch: self.epoch,
            entity_id,
            entity_revision: revision,
            authority: Authority::ProvisionalObservation,
            observed_at_ns: 0,
            producer: None,
            journal: None,
            payload,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use aiperf_core::model::agent::stop::AgentStopReason;
    use aiperf_core::model::agent::stop::InfrastructureCause;
    use aiperf_core::model::agent::stop::ProviderFailureClass;
    use aiperf_eval::model::observe::capability::{Capability, CapabilityMap, CapabilityStatus};
    use aiperf_eval::model::observe::identity::RunIdentity;
    use aiperf_eval::model::observe::reducer::{Projector, ProjectorClock};
    use aiperf_eval::model::observe::sink::ObservationSink;
    use aiperf_eval::model::observe::sink::recording::RecordingSink;
    use aiperf_eval::model::report::classification::TrialClassification;
    use aiperf_eval::model::report::vocabulary::Authority as ScoreAuthority;
    use aiperf_eval::model::wire::eval_run::event::decode_eval_run_event;
    use aiperf_eval::model::wire::journal::EvalJournalEvent;
    use aiperf_eval::model::wire::journal::JOURNAL_SCHEMA;
    use aiperf_eval::model::wire::retry::RetryCause;
    use aiperf_eval::model::wire::step::identity::StepKey;
    use aiperf_eval::model::wire::trial::identity::RepetitionKey;
    use aiperf_eval::model::wire::trial::identity::RunRelativePath;
    use aiperf_eval::model::wire::trial::identity::TrialKey;
    use aiperf_eval::model::wire::trial::stage::TrialStage;
    use aiperf_eval::runs::journal::EvalJournalRecord;
    use aiperf_eval::runs::scheduler::frame_channel::{FRAME_CHANNEL_CAPACITY, FrameChannel};
    use aiperf_eval::runs::scheduler::live::{
        EvalRunLive, ModelCallObservation, TrialBudgetObservation,
    };
    use aiperf_eval::runs::scheduler::observe::ObservationAdapter;
    use aiperf_eval::runs::scheduler::observe_v2::EvalRunEventProducer;
    use aiperf_eval::runs::scheduler::progress::EvalRunProgress;

    use super::*;

    const RUN: &str = "run-web-wire";
    const EPOCH: ObservationEpoch = ObservationEpoch(0);

    fn trial_in(profile: &str, task: &str) -> RepetitionKey {
        RepetitionKey {
            endpoint_profile_id: profile.to_owned(),
            task_id: task.to_owned(),
            repetition_index: 0,
        }
    }

    fn repetition(task: &str) -> RepetitionKey {
        trial_in("p", task)
    }

    fn key_in(profile: &str, task: &str, index: u32) -> TrialKey {
        TrialKey {
            repetition: trial_in(profile, task),
            trial_index: index,
        }
    }

    fn key(task: &str, index: u32) -> TrialKey {
        key_in("p", task, index)
    }

    /// The admitted membership: two trials on profile `p` and one on profile
    /// `q` (whose first call fails on credentials below).
    fn membership() -> Vec<RepetitionKey> {
        vec![
            repetition("alpha"),
            repetition("beta"),
            trial_in("q", "gamma"),
        ]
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
            aiperf: "aiperf test".to_owned(),
        }
    }

    fn started(task: &str, index: u32, verify_only: bool) -> EvalJournalEvent {
        EvalJournalEvent::TrialStarted {
            key: key(task, index),
            verify_only,
        }
    }

    /// A scored terminal carrying every journal evidence field.
    fn finished(task: &str, index: u32, passed: bool) -> EvalJournalEvent {
        EvalJournalEvent::TrialFinished {
            key: key(task, index),
            classification: TrialClassification::Scored {
                passed,
                authority: ScoreAuthority::AiperfVerified,
            },
            reward: passed.then_some(1.0),
            record: RunRelativePath::new("records/p/verify-0/verification.json").expect("safe"),
            trajectory_sha256: Some("a".repeat(64)),
            stop: Some(AgentStopReason::Submitted),
            frozen_patch: true,
            session_retire_errors: 2,
        }
    }

    /// An infrastructure-failed terminal (the retryable kind).
    fn infra_failed(task: &str, index: u32) -> EvalJournalEvent {
        EvalJournalEvent::TrialFinished {
            key: key(task, index),
            classification: TrialClassification::InfrastructureFailed {
                cause: InfrastructureCause::ContainerLost,
                trials: 1,
            },
            reward: None,
            record: RunRelativePath::new("records/p/verify-0/verification.json").expect("safe"),
            trajectory_sha256: Some("a".repeat(64)),
            stop: None,
            frozen_patch: true,
            session_retire_errors: 0,
        }
    }

    /// One step of a scripted pass, driven identically through both channels.
    /// The journal event rides inline: a scripted step is built once per
    /// test, never queued, so boxing buys nothing here.
    #[allow(clippy::large_enum_variant)]
    #[derive(Clone)]
    enum Step {
        Append(u64, EvalJournalEvent),
        Stage(TrialKey, TrialStage),
        Budget(TrialKey, TrialBudgetObservation),
        Call(TrialKey, ModelCallObservation),
        Admission(bool),
    }

    /// The pass's committed prefix: opened, started, sealed, one step record
    /// (unprojected), finished.
    fn prefix() -> Vec<EvalJournalRecord> {
        vec![
            record(0, opened(0)),
            record(1, started("alpha", 0, false)),
            record(
                2,
                EvalJournalEvent::AgentStageSealed {
                    key: key("alpha", 0),
                    trajectory_sha256: "a".repeat(64),
                },
            ),
            record(
                3,
                EvalJournalEvent::StepAgentRecorded {
                    step: StepKey {
                        attempt: key("alpha", 0),
                        plan_digest: "d".repeat(64),
                        ordinal: 0,
                    },
                    record: RunRelativePath::new(
                        "trials/p/alpha/rep-0/trial-0/step-0/session.json",
                    )
                    .expect("safe"),
                },
            ),
            record(4, finished("alpha", 0, true)),
        ]
    }

    /// The steps every scripted pass runs: journal appends interleaved with
    /// the live observations the suite makes. Every append is a journal-valid
    /// transition (the producer reduces each through the suite's own
    /// `ProgressState`): beta starts, fails on infrastructure, retries
    /// verify-only on its frozen patch, and passes; profile `q`'s first call
    /// fails on credentials, aborting its remaining admission.
    fn script() -> Vec<Step> {
        vec![
            Step::Append(5, started("beta", 0, false)),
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
                    cached_prompt_tokens: 40,
                    completion_tokens: 10,
                },
            ),
            // A call settled before issue never reached the endpoint; it is
            // still reported, with `is_issued: false`.
            Step::Call(key("beta", 0), ModelCallObservation::default()),
            // An issued failure carries no usage and no spans.
            Step::Call(
                key("beta", 0),
                ModelCallObservation {
                    is_issued: true,
                    ..ModelCallObservation::default()
                },
            ),
            // A completed call with all-zero usage carries unknown usage
            // (the request plane zero-defaults unreported fields), never
            // zero — the presence rule both translations apply.
            Step::Call(
                key("beta", 0),
                ModelCallObservation {
                    is_issued: true,
                    is_completed: true,
                    latency: Some(Duration::from_millis(40)),
                    ..ModelCallObservation::default()
                },
            ),
            Step::Admission(true),
            Step::Admission(false),
            Step::Append(6, infra_failed("beta", 0)),
            Step::Append(
                7,
                EvalJournalEvent::TrialRetry {
                    key: key("beta", 0),
                    cause: RetryCause::Infrastructure {
                        cause: InfrastructureCause::ContainerLost,
                    },
                    verify_only: true,
                },
            ),
            Step::Append(8, started("beta", 0, true)),
            Step::Append(9, finished("beta", 0, true)),
            Step::Append(
                10,
                EvalJournalEvent::ProfileAborted {
                    endpoint_profile_id: "q".to_owned(),
                    class: ProviderFailureClass::Auth,
                },
            ),
            Step::Append(11, EvalJournalEvent::Closed { complete: false }),
        ]
    }

    /// The private channel: the suite's observation adapter the web viewer
    /// is fed from today.
    fn private_envelopes(
        steps: &[Step],
    ) -> Vec<aiperf_eval::model::observe::envelope::ObservationEnvelope> {
        let sink = Arc::new(RecordingSink::default());
        let adapter = ObservationAdapter::new(sink.clone(), RUN.to_owned(), EPOCH);
        adapter.replay(&membership(), 2, &[], &prefix());
        for step in steps {
            match step {
                Step::Append(seq, event) => adapter.appended(*seq, event.clone()),
                Step::Stage(key, stage) => adapter.stage(key, *stage),
                Step::Budget(key, budget) => adapter.budget(key, *budget),
                Step::Call(key, call) => adapter.model_call(key, *call),
                Step::Admission(is_paused) => adapter.admission_paused(*is_paused),
            }
        }
        sink.envelopes()
    }

    /// The wire channel: the producer's frames, carried by the real bounded
    /// in-process transport, decoded and reduced, then stamped by the same
    /// sink the private channel records through.
    ///
    /// The transport is not a stand-in: the equivalence below is only
    /// meaningful over the channel production uses. Returns the reduced
    /// envelopes and the transport's drop accounting, so a caller proves the
    /// comparison is not satisfied by loss.
    fn wire_envelopes(
        steps: &[Step],
    ) -> (
        Vec<aiperf_eval::model::observe::envelope::ObservationEnvelope>,
        aiperf_eval::runs::scheduler::frame_channel::FrameDropCounts,
    ) {
        let (channel, receiver) = FrameChannel::new(FRAME_CHANNEL_CAPACITY);
        // The web view has no subtitle slot; the producer's is `None` here
        // exactly as the serving edge constructs it.
        let producer = EvalRunEventProducer::new(Arc::new(channel), RUN.to_owned(), None);
        producer.replay(&membership(), 2, &[], &prefix());
        for step in steps {
            match step {
                Step::Append(seq, event) => producer.appended(*seq, event.clone()),
                Step::Stage(key, stage) => producer.stage(key, *stage),
                Step::Budget(key, budget) => producer.budget(key, *budget),
                Step::Call(key, call) => producer.model_call(key, *call),
                Step::Admission(is_paused) => producer.admission_paused(*is_paused),
            }
        }
        // The producer is the channel's only producer end: dropping it ends
        // the stream, exactly as the server's drain sees it end.
        drop(producer);
        let sink = Arc::new(RecordingSink::default());
        let mut reducer = WebWireReducer::new(EPOCH);
        while let Some(frame) = receiver.recv() {
            let event = decode_eval_run_event(frame.as_bytes()).expect("every frame decodes");
            let reduction = reducer.apply(&event);
            assert!(
                reduction.gaps.is_empty(),
                "a healthy scripted run surfaces no coverage gaps: {:?}",
                reduction.gaps
            );
            for draft in reduction.drafts {
                sink.emit(draft);
            }
        }
        (sink.envelopes(), receiver.drop_counts())
    }

    /// The `kind` tag of a serialized observe payload.
    fn payload_kind(payload: &ObservationPayload) -> String {
        serde_json::to_value(payload)
            .expect("a payload serializes")
            .get("kind")
            .and_then(serde_json::Value::as_str)
            .expect("the payload's kind tag")
            .to_owned()
    }

    /// A fixed projector clock so two projections compare without a wall
    /// clock.
    struct FixedClock;

    impl ProjectorClock for FixedClock {
        fn now_ns(&self) -> i64 {
            1_700_000_000_000_000_000
        }
    }

    /// The projection one envelope stream builds, at one fixed instant.
    fn project(envelopes: &[aiperf_eval::model::observe::envelope::ObservationEnvelope]) -> String {
        let mut capabilities = CapabilityMap::default();
        capabilities.set(Capability::CommittedLifecycle, CapabilityStatus::Available);
        let mut projector = Projector::new(
            RunIdentity {
                run_id: RUN.to_owned(),
                deployment: None,
            },
            EPOCH,
            capabilities,
            Arc::new(FixedClock),
        )
        .expect("the test run identity satisfies the bounds");
        for envelope in envelopes {
            projector
                .apply(envelope)
                .expect("a scripted run's envelope applies");
        }
        serde_json::to_string(&projector.snapshot()).expect("the snapshot serializes")
    }

    /// The wire contract: for one run, the wire-fed projection and the
    /// privately-fed projection are the same projection — envelope for
    /// envelope, and in the snapshot the page renders.
    #[test]
    fn a_wire_fed_projection_matches_a_privately_fed_projection_for_the_same_run() {
        let steps = script();
        let private = private_envelopes(&steps);
        let (wire, drops) = wire_envelopes(&steps);
        assert_eq!(
            drops,
            aiperf_eval::runs::scheduler::frame_channel::FrameDropCounts::default(),
            "the local transport must not lose a frame of a scripted pass"
        );
        assert_eq!(
            wire, private,
            "the wire channel must reproduce the private channel's envelopes"
        );
        assert_eq!(
            project(&wire),
            project(&private),
            "the two channels must leave the page's projection identical"
        );
        // The comparison is not vacuous: the script exercises every fact
        // class the page renders — the seed, the generation open, a seal, an
        // unprojected step record, terminals with full evidence, a retry, a
        // profile abort, the close, and live stage/budget/call/admission.
        let kinds: Vec<String> = private
            .iter()
            .map(|envelope| payload_kind(&envelope.payload))
            .collect();
        for expected in [
            "membership_seeded",
            "generation_opened",
            "trial_started",
            "agent_stage_sealed",
            "lifecycle_record_unprojected",
            "trial_finished",
            "trial_retry",
            "profile_aborted",
            "generation_closed",
            "trial_stage_changed",
            "trial_budget_known",
            "model_call_settled",
            "admission_paused",
        ] {
            assert!(
                kinds.iter().any(|kind| kind == expected),
                "missing {expected}: {kinds:?}"
            );
        }
    }

    /// A fact naming a trial the plan does not hold never reaches the
    /// projection on either channel: the wire producer's admission refuses
    /// the frame outright, and the projector refuses the privately emitted
    /// envelope — the wire path simply loses the fact earlier, with the loss
    /// counted instead of projected-and-refused.
    #[test]
    fn an_unplanned_trial_is_dropped_on_both_channels() {
        // The unplanned fact precedes the close (the suite's observation
        // window ends at it).
        let steps = vec![
            Step::Stage(key("gamma", 0), TrialStage::Agent),
            Step::Append(5, EvalJournalEvent::Closed { complete: false }),
        ];
        let private = private_envelopes(&steps);
        let (wire, drops) = wire_envelopes(&steps);
        // The private channel emits the envelope (the adapter has no plan
        // gate); the wire channel never carries the frame.
        assert!(
            private.iter().any(|envelope| matches!(
                envelope.payload,
                ObservationPayload::TrialStageChanged { .. }
            )),
            "the private adapter emits the unplanned fact for the projector to refuse"
        );
        assert!(
            !wire.iter().any(|envelope| matches!(
                envelope.payload,
                ObservationPayload::TrialStageChanged { .. }
            )),
            "the wire producer's admission refused the unplanned trial"
        );
        // And the refusal is a counted producer-side drop — provisional
        // class, refused reason — not a silent one.
        assert_eq!(drops.provisional, 1);
        assert_eq!(drops.refused, 1);
        // The private channel's gate is the projector's membership: the
        // unplanned envelope it emitted fails closed there.
        let gamma = private
            .iter()
            .find(|envelope| {
                matches!(
                    envelope.payload,
                    ObservationPayload::TrialStageChanged { .. }
                )
            })
            .expect("the private adapter emitted the unplanned fact");
        let mut capabilities = CapabilityMap::default();
        capabilities.set(Capability::CommittedLifecycle, CapabilityStatus::Available);
        let mut projector = Projector::new(
            RunIdentity {
                run_id: RUN.to_owned(),
                deployment: None,
            },
            EPOCH,
            capabilities,
            Arc::new(FixedClock),
        )
        .expect("the test run identity satisfies the bounds");
        // Seeded with the membership (the private stream's first envelope),
        // the unplanned trial's fact is an identity violation.
        projector.apply(&private[0]).expect("the seed applies");
        assert!(
            projector.apply(gamma).is_err(),
            "the projector refuses the unplanned trial's envelope"
        );
    }
}
