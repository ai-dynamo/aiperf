// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Suite-side observation adapters: passive [`EvalRunProgress`] and
//! [`EvalRunLive`] implementations translating suite lifecycle and live
//! activity into `aiperf-eval-model::observe` envelopes.
//!
//! Observation is a side-channel: a callback builds one envelope and queues
//! it — no I/O, no blocking, no clock reads — and never changes scheduling,
//! agent actions, scoring, retry policy, journal authority, or cleanup.
//! Committed lifecycle envelopes carry the dense journal sequence as their
//! entity revision and their journal position in its own field; provisional
//! envelopes draw revisions from one process-global counter (the contract
//! requires only per-entity monotonicity, and a global counter's per-entity
//! subsequence is monotone).
//!
//! Timestamps: the journal record's `at_ns` is the suite clock's
//! process-relative append time, never an observer receipt time, so no
//! envelope this adapter emits reuses it. Replayed records, the appended
//! callback (which receives only `(seq, event)` without the record's
//! `at_ns`), and live envelopes all carry the documented unstamped sentinel
//! `observed_at_ns = 0` — the serving edge stamps receipt time — while the
//! durable ordering travels in the journal position. (The suite's injected
//! clock is `Rc`-based — not `Send` — so it is unreachable from this
//! `Send + Sync` observer without trait changes owned by another slice.)
//! The adapter never calls `SystemTime`/`Instant`.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Duration;

use crate::model::observe::authority::Authority;
use crate::model::observe::envelope::EnvelopeDraft;
use crate::model::observe::identity::{
    EntityId, EntityRevision, JournalPosition, ObservationEpoch,
};
use crate::model::observe::payload::{ObservationPayload, RetryCauseObservation, SettledUsage};
use crate::model::observe::sink::ObservationSink;
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::identity::TrialKey;

use super::journal::EvalJournalRecord;
use super::live::{EvalRunLive, ModelCallObservation, TrialBudgetObservation};
use super::progress::EvalRunProgress;
use crate::model::wire::journal::EvalJournalEvent;

/// The passive suite observation adapter.
///
/// One adapter serves both observer traits: [`EvalRunProgress`] for committed
/// journal lifecycle (replayed history and appended records, observed only
/// after their durable sync) and [`EvalRunLive`] for provisional live activity.
/// Provisional entity revisions come from a single global counter; see the
/// module documentation for the monotonicity argument.
pub struct ObservationAdapter {
    sink: Arc<dyn ObservationSink>,
    run_id: String,
    epoch: ObservationEpoch,
    /// The next provisional entity revision, shared with the per-trial
    /// span observers this adapter mints: span envelopes and the
    /// adapter's own live facts draw from one counter, and a global
    /// counter's per-entity subsequence is monotone (see the module
    /// documentation).
    live_revisions: Arc<AtomicU64>,
    /// The journal generation appended records belong to: seeded by
    /// [`EvalRunProgress::replay`] and advanced by each appended `Opened`.
    /// Appended records precede any replay only in generation 0, the default.
    current_generation: AtomicU32,
}

impl ObservationAdapter {
    /// An adapter emitting into `sink` for `run_id` under `epoch`.
    #[must_use]
    pub fn new(sink: Arc<dyn ObservationSink>, run_id: String, epoch: ObservationEpoch) -> Self {
        Self {
            sink,
            run_id,
            epoch,
            live_revisions: Arc::new(AtomicU64::new(0)),
            current_generation: AtomicU32::new(0),
        }
    }

    /// The per-trial span observer translating the trial's
    /// trajectory records into live session/model-call/tool-invocation span
    /// envelopes (see [`super::observe_trial`]). The observer shares this
    /// adapter's sink, run identity, epoch, and provisional revision
    /// counter, so span envelopes interleave with the adapter's own live
    /// observations under one monotone revision space.
    #[must_use]
    pub fn trial_span_observer(&self, key: &TrialKey) -> super::observe_trial::TrialSpanObserver {
        super::observe_trial::TrialSpanObserver::new(
            self.sink.clone(),
            self.run_id.clone(),
            self.epoch,
            self.live_revisions.clone(),
            key.clone(),
        )
    }

    /// Queues one envelope. A sink disabled mid-flight is never emitted
    /// into; [`ObservationSink::is_enabled`] is required to be cheap.
    fn emit(
        &self,
        entity_id: EntityId,
        entity_revision: EntityRevision,
        authority: Authority,
        observed_at_ns: i64,
        journal: Option<JournalPosition>,
        payload: ObservationPayload,
    ) {
        if !self.sink.is_enabled() {
            return;
        }
        self.sink.emit(EnvelopeDraft {
            run_id: self.run_id.clone(),
            observation_epoch: self.epoch,
            entity_id,
            entity_revision,
            authority,
            observed_at_ns,
            producer: None,
            journal,
            payload,
        });
    }

    /// Queues one committed envelope for a replayed journal record. The
    /// record's `at_ns` is the suite clock's process-relative append time,
    /// never an observer receipt time, so the envelope carries the
    /// documented unstamped sentinel (0) and the serving edge stamps receipt
    /// time; the durable ordering travels in the journal position.
    fn emit_replayed(&self, generation: u32, record: &EvalJournalRecord) {
        let position = JournalPosition {
            generation,
            seq: record.seq,
        };
        let (entity_id, payload) = committed_translation(&record.event);
        self.emit(
            entity_id,
            EntityRevision(record.seq),
            Authority::CommittedLifecycle,
            0,
            Some(position),
            payload,
        );
    }

    /// Queues one provisional envelope with the next global live revision.
    /// `observed_at_ns` is 0: the serving edge stamps receipt time (see the
    /// module documentation).
    fn emit_live(&self, entity_id: EntityId, payload: ObservationPayload) {
        let revision = EntityRevision(self.live_revisions.fetch_add(1, Ordering::Relaxed));
        self.emit(
            entity_id,
            revision,
            Authority::ProvisionalObservation,
            0,
            None,
            payload,
        );
    }
}

impl EvalRunProgress for ObservationAdapter {
    fn is_enabled(&self) -> bool {
        self.sink.is_enabled()
    }

    fn replay(
        &self,
        repetitions: &[RepetitionKey],
        concurrency: usize,
        history: &[Vec<EvalJournalRecord>],
        records: &[EvalJournalRecord],
    ) {
        // The resolved membership is seeded, never inferred from rows that
        // arrive later. It is synthesized at replay rather than journaled,
        // so it carries no journal position; its observation time is stamped
        // at the serving edge like every non-record emission.
        self.emit(
            EntityId::Run,
            EntityRevision(0),
            Authority::CommittedLifecycle,
            0,
            None,
            ObservationPayload::MembershipSeeded {
                repetitions: repetitions.to_vec(),
                concurrency: u32::try_from(concurrency).unwrap_or(u32::MAX),
            },
        );
        // `execute` loads history[i] from `journal.<i>.jsonl` after
        // validating its Opened record, so the index is the generation.
        for (index, generation_records) in history.iter().enumerate() {
            let generation = u32::try_from(index).unwrap_or(u32::MAX);
            for record in generation_records {
                self.emit_replayed(generation, record);
            }
        }
        // Mirror `execute`: the current generation is its Opened record's
        // generation, or the count of prior generations when it has none.
        let generation = match records.first().map(|record| &record.event) {
            Some(EvalJournalEvent::Opened { generation, .. }) => *generation,
            _ => u32::try_from(history.len()).unwrap_or(u32::MAX),
        };
        self.current_generation.store(generation, Ordering::Relaxed);
        for record in records {
            self.emit_replayed(generation, record);
        }
    }

    fn appended(&self, seq: u64, event: EvalJournalEvent) {
        // A new generation's Opened advances the tracked generation before
        // its own position is computed, so the Opened carries its own
        // generation.
        if let EvalJournalEvent::Opened { generation, .. } = &event {
            self.current_generation
                .store(*generation, Ordering::Relaxed);
        }
        let position = JournalPosition {
            generation: self.current_generation.load(Ordering::Relaxed),
            seq,
        };
        let (entity_id, payload) = committed_translation(&event);
        // The callback receives `(seq, event)` without the record's `at_ns`;
        // the journal file keeps the append timestamp and the serving edge
        // stamps receipt time (see the module documentation).
        self.emit(
            entity_id,
            EntityRevision(seq),
            Authority::CommittedLifecycle,
            0,
            Some(position),
            payload,
        );
    }
}

impl EvalRunLive for ObservationAdapter {
    fn stage(&self, key: &TrialKey, stage: crate::model::wire::trial::stage::TrialStage) {
        self.emit_live(
            EntityId::Trial { trial: key.clone() },
            ObservationPayload::TrialStageChanged { stage },
        );
    }

    fn budget(&self, key: &TrialKey, budget: TrialBudgetObservation) {
        self.emit_live(
            EntityId::Trial { trial: key.clone() },
            ObservationPayload::TrialBudgetKnown {
                model_calls: budget.model_calls,
                wall_time_ns: budget.wall_time.map(duration_ns),
            },
        );
    }

    fn model_call(&self, key: &TrialKey, call: ModelCallObservation) {
        // Usage is genuine only when the call completed AND a nonzero field
        // establishes the provider reported it: `ModelCallObservation::of`
        // fills token values from the server-reported usage of a
        // `ModelCallOutcome::Completed`, but the request plane zero-defaults
        // missing fields (runtime agent client), so a completed call with
        // all-zero usage carries unknown usage. Unknown is never reported as
        // zero — the same presence rule as the per-call translator's
        // `present_usage` (field-level presence within a reported call is not
        // recoverable; that upstream loss predates the observation surface).
        let usage = (call.is_completed
            && (call.prompt_tokens > 0
                || call.cached_prompt_tokens > 0
                || call.completion_tokens > 0))
            .then_some(SettledUsage {
                prompt_tokens: call.prompt_tokens,
                cached_prompt_tokens: call.cached_prompt_tokens,
                completion_tokens: call.completion_tokens,
            });
        self.emit_live(
            EntityId::Trial { trial: key.clone() },
            ObservationPayload::ModelCallSettled {
                is_issued: call.is_issued,
                is_completed: call.is_completed,
                latency_ns: call.latency.map(duration_ns),
                time_to_first_token_ns: call.time_to_first_token.map(duration_ns),
                usage,
                // The trial-level observation carries no
                // request-plane join key; the per-call entity owns it.
                record_uuid: None,
            },
        );
    }

    fn admission_paused(&self, is_paused: bool) {
        // The trait carries no pause reason; none is invented here. The
        // generation tag is the producer's causality: the breaker trips while
        // the current generation executes (`replay` seeds the generation and
        // each appended `Opened` advances it before its own emission), so the
        // fact belongs to that generation — the reducer orders a retained
        // pause against a journal-repair-replayed open of that generation by
        // it, even when every committed record of the generation dropped.
        self.emit_live(
            EntityId::Run,
            ObservationPayload::AdmissionPaused {
                is_paused,
                reason: None,
                generation: self.current_generation.load(Ordering::Relaxed),
            },
        );
    }

    fn span_observer(
        &self,
        key: &TrialKey,
    ) -> Option<aiperf_results::agent::observe::TrajectoryRecordObserver> {
        if !self.sink.is_enabled() {
            return None;
        }
        Some(self.trial_span_observer(key).into_record_callback())
    }
}

/// Translates one committed journal event into its observation entity and
/// payload, field-for-field for every variant with an explicit arm.
///
/// The catch-all projects any variant without an explicit arm as
/// [`ObservationPayload::LifecycleRecordUnprojected`], retaining its journal
/// position and committed authority and never dropping it, until an explicit
/// mapping lands.
#[allow(unreachable_patterns)]
fn committed_translation(event: &EvalJournalEvent) -> (EntityId, ObservationPayload) {
    match event {
        EvalJournalEvent::Opened {
            generation,
            plan_digest,
            comparability_key,
            aiperf,
            ..
        } => (
            EntityId::Run,
            ObservationPayload::GenerationOpened {
                generation: *generation,
                plan_digest: plan_digest.clone(),
                comparability_key: comparability_key.clone(),
                aiperf: aiperf.clone(),
            },
        ),
        EvalJournalEvent::TrialStarted { key, verify_only } => (
            EntityId::Trial { trial: key.clone() },
            ObservationPayload::TrialStarted {
                verify_only: *verify_only,
            },
        ),
        EvalJournalEvent::AgentStageSealed {
            key,
            trajectory_sha256,
        } => (
            EntityId::Trial { trial: key.clone() },
            ObservationPayload::AgentStageSealed {
                trajectory_sha256: trajectory_sha256.clone(),
            },
        ),
        EvalJournalEvent::TrialFinished {
            key,
            classification,
            reward,
            record,
            trajectory_sha256,
            stop,
            frozen_patch,
            session_retire_errors,
        } => (
            EntityId::Trial { trial: key.clone() },
            ObservationPayload::TrialFinished {
                classification: *classification,
                reward: *reward,
                record: record.clone(),
                trajectory_sha256: trajectory_sha256.clone(),
                stop: *stop,
                frozen_patch: *frozen_patch,
                session_retire_errors: *session_retire_errors,
            },
        ),
        EvalJournalEvent::TrialRetry {
            key,
            cause,
            verify_only,
        } => (
            EntityId::Trial { trial: key.clone() },
            ObservationPayload::TrialRetry {
                cause: RetryCauseObservation::from(*cause),
                verify_only: *verify_only,
            },
        ),
        EvalJournalEvent::ProfileAborted {
            endpoint_profile_id,
            class,
        } => (
            EntityId::Profile {
                endpoint_profile_id: endpoint_profile_id.clone(),
            },
            ObservationPayload::ProfileAborted { class: *class },
        ),
        EvalJournalEvent::Closed { complete } => (
            EntityId::Run,
            ObservationPayload::GenerationClosed {
                complete: *complete,
            },
        ),
        other => (
            // An unmapped record cannot be attributed narrower than the run
            // without interpreting it.
            EntityId::Run,
            ObservationPayload::LifecycleRecordUnprojected {
                record_kind: unprojected_record_kind(other),
            },
        ),
    }
}

/// The record-kind tag of an unmapped journal event, read off its serialized
/// form. `"unknown"` when serialization fails: the journal's internal `kind`
/// tagging makes that unreachable in practice, but the seam never panics and
/// never guesses a real kind.
fn unprojected_record_kind(event: &EvalJournalEvent) -> String {
    match serde_json::to_value(event) {
        Ok(value) => record_kind_of(&value),
        Err(_) => "unknown".to_owned(),
    }
}

/// The `kind` tag of a serialized journal record.
fn record_kind_of(value: &serde_json::Value) -> String {
    value
        .get("kind")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("unknown")
        .to_owned()
}

/// A duration in nanoseconds, saturating at `u64::MAX` (~584 years) rather
/// than wrapping.
fn duration_ns(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::observe::capability::CapabilityMap;
    use crate::model::observe::identity::RunIdentity;
    use crate::model::observe::reducer::{ApplyOutcome, Projector, ProjectorClock};
    use crate::model::observe::sink::recording::RecordingSink;
    use crate::model::report::classification::TrialClassification;
    use crate::model::report::vocabulary::Authority as ScoreAuthority;
    use crate::model::wire::retry::RetryCause;
    use crate::model::wire::trial::identity::RunRelativePath;
    use crate::model::wire::trial::stage::TrialStage;
    use aiperf_core::model::agent::stop::AgentStopReason;
    use aiperf_core::model::agent::stop::InfrastructureCause;
    use aiperf_core::model::agent::stop::ProviderFailureClass;
    use aiperf_core::model::agent::trajectory::Usage;
    use aiperf_core::model::exchange::measure::FinishReason;
    use aiperf_core::model::exchange::wire::ChatMessage;
    use aiperf_core::model::exchange::wire::ChatRole;
    use aiperf_engine::kernel::agent::model::ModelCallOutcome;

    /// A pinned projector clock for the reducer-wiring tests.
    struct FixedClock;

    impl ProjectorClock for FixedClock {
        fn now_ns(&self) -> i64 {
            0
        }
    }

    fn repetition() -> RepetitionKey {
        RepetitionKey {
            endpoint_profile_id: "profile-a".to_owned(),
            task_id: "task-1".to_owned(),
            repetition_index: 2,
        }
    }

    fn trial(trial_index: u32) -> TrialKey {
        TrialKey {
            repetition: repetition(),
            trial_index,
        }
    }

    fn record(seq: u64, at_ns: i64, event: EvalJournalEvent) -> EvalJournalRecord {
        EvalJournalRecord { seq, at_ns, event }
    }

    fn opened(generation: u32) -> EvalJournalEvent {
        EvalJournalEvent::Opened {
            schema: crate::model::wire::journal::JOURNAL_SCHEMA.to_owned(),
            generation,
            plan_digest: "plan-digest".to_owned(),
            comparability_key: "comparability-key".to_owned(),
            aiperf: "aiperf 1.0".to_owned(),
        }
    }

    fn recording_adapter() -> (Arc<RecordingSink>, ObservationAdapter) {
        let sink = Arc::new(RecordingSink::default());
        let adapter =
            ObservationAdapter::new(sink.clone(), "run-1".to_owned(), ObservationEpoch(7));
        (sink, adapter)
    }

    #[test]
    fn appended_translates_every_known_variant_field_for_field() {
        let (sink, adapter) = recording_adapter();
        let key = trial(0);
        let finished = || EvalJournalEvent::TrialFinished {
            key: key.clone(),
            classification: TrialClassification::Scored {
                passed: true,
                authority: ScoreAuthority::AiperfVerified,
            },
            reward: Some(1.0),
            record: RunRelativePath::new("records/profile-a/verify-0/verification.json")
                .expect("valid run-relative path"),
            trajectory_sha256: Some("abc123".to_owned()),
            stop: Some(AgentStopReason::ProviderFailed {
                class: ProviderFailureClass::Auth,
            }),
            frozen_patch: true,
            session_retire_errors: 3,
        };
        let events = vec![
            opened(0),
            EvalJournalEvent::TrialStarted {
                key: key.clone(),
                verify_only: true,
            },
            EvalJournalEvent::AgentStageSealed {
                key: key.clone(),
                trajectory_sha256: "abc123".to_owned(),
            },
            finished(),
            EvalJournalEvent::TrialRetry {
                key: key.clone(),
                cause: RetryCause::Provider {
                    class: ProviderFailureClass::Unavailable,
                },
                verify_only: false,
            },
            EvalJournalEvent::TrialRetry {
                key: key.clone(),
                cause: RetryCause::Infrastructure {
                    cause: InfrastructureCause::EnvironmentOpen,
                },
                verify_only: true,
            },
            EvalJournalEvent::ProfileAborted {
                endpoint_profile_id: "profile-a".to_owned(),
                class: ProviderFailureClass::ModelNotFound,
            },
            EvalJournalEvent::Closed { complete: false },
        ];
        let count = events.len();
        for (seq, event) in events.into_iter().enumerate() {
            adapter.appended(seq as u64, event);
        }

        let envelopes = sink.envelopes();
        assert_eq!(envelopes.len(), count);
        for (seq, envelope) in envelopes.iter().enumerate() {
            assert_eq!(envelope.run_id, "run-1");
            assert_eq!(envelope.observation_epoch, ObservationEpoch(7));
            assert_eq!(envelope.authority, Authority::CommittedLifecycle);
            assert_eq!(envelope.entity_revision, EntityRevision(seq as u64));
            assert_eq!(
                envelope.journal,
                Some(JournalPosition {
                    generation: 0,
                    seq: seq as u64,
                })
            );
            assert_eq!(envelope.producer, None);
        }

        let entity_trial = EntityId::Trial { trial: key.clone() };
        let expected: Vec<(EntityId, ObservationPayload)> = vec![
            (
                EntityId::Run,
                ObservationPayload::GenerationOpened {
                    generation: 0,
                    plan_digest: "plan-digest".to_owned(),
                    comparability_key: "comparability-key".to_owned(),
                    aiperf: "aiperf 1.0".to_owned(),
                },
            ),
            (
                entity_trial.clone(),
                ObservationPayload::TrialStarted { verify_only: true },
            ),
            (
                entity_trial.clone(),
                ObservationPayload::AgentStageSealed {
                    trajectory_sha256: "abc123".to_owned(),
                },
            ),
            (
                entity_trial.clone(),
                ObservationPayload::TrialFinished {
                    classification: TrialClassification::Scored {
                        passed: true,
                        authority: ScoreAuthority::AiperfVerified,
                    },
                    reward: Some(1.0),
                    record: RunRelativePath::new("records/profile-a/verify-0/verification.json")
                        .expect("valid run-relative path"),
                    trajectory_sha256: Some("abc123".to_owned()),
                    stop: Some(AgentStopReason::ProviderFailed {
                        class: ProviderFailureClass::Auth,
                    }),
                    frozen_patch: true,
                    session_retire_errors: 3,
                },
            ),
            (
                entity_trial.clone(),
                ObservationPayload::TrialRetry {
                    cause: RetryCauseObservation::Provider {
                        class: ProviderFailureClass::Unavailable,
                    },
                    verify_only: false,
                },
            ),
            (
                entity_trial.clone(),
                ObservationPayload::TrialRetry {
                    cause: RetryCauseObservation::Infrastructure {
                        cause: InfrastructureCause::EnvironmentOpen,
                    },
                    verify_only: true,
                },
            ),
            (
                EntityId::Profile {
                    endpoint_profile_id: "profile-a".to_owned(),
                },
                ObservationPayload::ProfileAborted {
                    class: ProviderFailureClass::ModelNotFound,
                },
            ),
            (
                EntityId::Run,
                ObservationPayload::GenerationClosed { complete: false },
            ),
        ];
        for (envelope, (entity, payload)) in envelopes.iter().zip(expected) {
            assert_eq!(envelope.entity_id, entity);
            assert_eq!(envelope.payload, payload);
        }
    }

    #[test]
    fn replay_seeds_membership_then_replays_history_and_current_in_journal_order() {
        let (sink, adapter) = recording_adapter();
        let repetitions = vec![repetition()];
        let history = vec![vec![
            record(0, 100, opened(0)),
            record(
                1,
                110,
                EvalJournalEvent::TrialStarted {
                    key: trial(0),
                    verify_only: false,
                },
            ),
            record(2, 120, EvalJournalEvent::Closed { complete: true }),
        ]];
        let current = vec![
            record(0, 200, opened(1)),
            record(
                1,
                210,
                EvalJournalEvent::TrialStarted {
                    key: trial(1),
                    verify_only: true,
                },
            ),
        ];
        adapter.replay(&repetitions, 4, &history, &current);

        let envelopes = sink.envelopes();
        assert_eq!(envelopes.len(), 1 + 3 + 2);
        let membership = &envelopes[0];
        assert_eq!(membership.entity_id, EntityId::Run);
        assert_eq!(membership.authority, Authority::CommittedLifecycle);
        assert_eq!(membership.journal, None);
        assert_eq!(
            membership.payload,
            ObservationPayload::MembershipSeeded {
                repetitions: repetitions.clone(),
                concurrency: 4,
            }
        );

        let expected_positions = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)];
        for (envelope, (generation, seq)) in envelopes[1..].iter().zip(expected_positions) {
            assert_eq!(envelope.authority, Authority::CommittedLifecycle);
            assert_eq!(envelope.journal, Some(JournalPosition { generation, seq }));
            assert_eq!(envelope.entity_revision, EntityRevision(seq));
            // A replayed record's process-relative `at_ns` is never a
            // receipt time: the unstamped sentinel rides instead.
            assert_eq!(envelope.observed_at_ns, 0);
        }
        assert!(matches!(
            envelopes[1].payload,
            ObservationPayload::GenerationOpened { generation: 0, .. }
        ));
        assert!(matches!(
            envelopes[4].payload,
            ObservationPayload::GenerationOpened { generation: 1, .. }
        ));
    }

    #[test]
    fn replay_derives_the_current_generation_like_execute() {
        let (sink, adapter) = recording_adapter();
        // A current generation without a leading Opened falls back to the
        // count of prior generations, as `execute` does.
        let history = vec![vec![record(0, 100, opened(0))]];
        let current = vec![record(0, 200, EvalJournalEvent::Closed { complete: true })];
        adapter.replay(&[], 1, &history, &current);
        let envelopes = sink.envelopes();
        let closed = envelopes.last().expect("membership plus two records");
        assert_eq!(
            closed.journal,
            Some(JournalPosition {
                generation: 1,
                seq: 0
            })
        );

        // An appended Opened advances the generation its own position carries.
        // Envelope order: membership seed, the replayed record, then the two
        // appended events.
        let (sink, adapter) = recording_adapter();
        adapter.replay(&[], 1, &[], &[record(0, 50, opened(0))]);
        adapter.appended(1, opened(2));
        adapter.appended(2, EvalJournalEvent::Closed { complete: true });
        let envelopes = sink.envelopes();
        assert_eq!(
            envelopes[1].journal,
            Some(JournalPosition {
                generation: 0,
                seq: 0
            })
        );
        assert_eq!(
            envelopes[2].journal,
            Some(JournalPosition {
                generation: 2,
                seq: 1
            })
        );
        assert_eq!(
            envelopes[3].journal,
            Some(JournalPosition {
                generation: 2,
                seq: 2
            })
        );
    }

    #[test]
    fn unmapped_journal_variants_project_as_unprojected_records() {
        // The seam helper reads the serialized record's own kind tag, so a
        // future variant (e.g. step_sealed) keeps its identity and journal
        // position instead of being dropped.
        let value = serde_json::json!({
            "kind": "step_sealed",
            "key": {"repetition": {"endpoint_profile_id": "p", "task_id": "t", "repetition_index": 0}, "trial_index": 0},
        });
        assert_eq!(record_kind_of(&value), "step_sealed");
        assert_eq!(
            record_kind_of(&serde_json::json!({"unexpected": true})),
            "unknown"
        );
        // Every currently known variant serializes its own tag.
        assert_eq!(unprojected_record_kind(&opened(0)), "opened");
        // Known variants never project as unprojected.
        let (_, payload) = committed_translation(&EvalJournalEvent::Closed { complete: true });
        assert!(!matches!(
            payload,
            ObservationPayload::LifecycleRecordUnprojected { .. }
        ));
    }

    #[test]
    fn live_translations_preserve_unknown_versus_zero() {
        let (sink, adapter) = recording_adapter();
        let key = trial(0);

        adapter.stage(&key, TrialStage::Agent);
        adapter.budget(
            &key,
            TrialBudgetObservation {
                model_calls: Some(16),
                wall_time: Some(Duration::from_secs(60)),
            },
        );
        adapter.budget(&key, TrialBudgetObservation::default());
        // A completed call carries reported usage and both spans.
        let completed = ModelCallOutcome::Completed {
            message: ChatMessage {
                role: ChatRole::Assistant,
                content: Some("ok".into()),
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning: None,
            },
            finish: FinishReason::Stop,
            usage: Usage {
                prompt_tokens: 120,
                cached_prompt_tokens: 100,
                completion_tokens: 7,
            },
            record_uuid: uuid::Uuid::nil(),
            start_ns: 1_000,
            first_token_ns: Some(3_000),
            end_ns: 11_000,
        };
        adapter.model_call(&key, ModelCallObservation::of(&completed));
        // An issued failure carries no usage and no spans: unknown, not zero.
        adapter.model_call(
            &key,
            ModelCallObservation::of(&ModelCallOutcome::Failed {
                class: ProviderFailureClass::Unavailable,
            }),
        );
        // A pre-issue refusal is not issued.
        adapter.model_call(
            &key,
            ModelCallObservation::of(&ModelCallOutcome::ContextOverflow),
        );
        adapter.admission_paused(true);

        let envelopes = sink.envelopes();
        assert_eq!(envelopes.len(), 7);
        for envelope in &envelopes {
            assert_eq!(envelope.authority, Authority::ProvisionalObservation);
            assert_eq!(envelope.journal, None);
            // Live observed_at_ns is stamped at the serving edge.
            assert_eq!(envelope.observed_at_ns, 0);
        }
        assert_eq!(
            envelopes[0].payload,
            ObservationPayload::TrialStageChanged {
                stage: TrialStage::Agent,
            }
        );
        assert_eq!(
            envelopes[1].payload,
            ObservationPayload::TrialBudgetKnown {
                model_calls: Some(16),
                wall_time_ns: Some(60_000_000_000),
            }
        );
        assert_eq!(
            envelopes[2].payload,
            ObservationPayload::TrialBudgetKnown {
                model_calls: None,
                wall_time_ns: None,
            }
        );
        assert_eq!(
            envelopes[3].payload,
            ObservationPayload::ModelCallSettled {
                is_issued: true,
                is_completed: true,
                latency_ns: Some(10_000),
                time_to_first_token_ns: Some(2_000),
                usage: Some(SettledUsage {
                    prompt_tokens: 120,
                    cached_prompt_tokens: 100,
                    completion_tokens: 7,
                }),
                record_uuid: None,
            }
        );
        assert_eq!(
            envelopes[4].payload,
            ObservationPayload::ModelCallSettled {
                is_issued: true,
                is_completed: false,
                latency_ns: None,
                time_to_first_token_ns: None,
                usage: None,
                record_uuid: None,
            }
        );
        assert_eq!(
            envelopes[5].payload,
            ObservationPayload::ModelCallSettled {
                is_issued: false,
                is_completed: false,
                latency_ns: None,
                time_to_first_token_ns: None,
                usage: None,
                record_uuid: None,
            }
        );
        assert_eq!(
            envelopes[6].entity_id,
            EntityId::Run,
            "admission state is a run entity"
        );
        assert_eq!(
            envelopes[6].payload,
            ObservationPayload::AdmissionPaused {
                is_paused: true,
                reason: None,
                // No replay or appended Opened preceded it: generation 0.
                generation: 0,
            }
        );
    }

    /// The completed-all-zero regression case for the usage-presence rule:
    /// the request plane zero-defaults missing usage fields (runtime agent
    /// client), so a completed call whose token fields are all zero carries
    /// UNKNOWN usage — the adapter emits no `Some(0)`, and through the
    /// reducer the call counts as unknown usage, never zero-filled into the
    /// token totals.
    #[test]
    fn completed_all_zero_usage_counts_as_unknown_through_the_reducer() {
        let (sink, adapter) = recording_adapter();
        let key = trial(0);
        // The replayed seed makes the trial a member of the projection
        // below.
        adapter.replay(&[repetition()], 1, &[], &[]);
        let completed_zero = ModelCallOutcome::Completed {
            message: ChatMessage {
                role: ChatRole::Assistant,
                content: Some("ok".into()),
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning: None,
            },
            finish: FinishReason::Stop,
            usage: Usage::default(),
            record_uuid: uuid::Uuid::nil(),
            start_ns: 1_000,
            first_token_ns: None,
            end_ns: 2_000,
        };
        adapter.model_call(&key, ModelCallObservation::of(&completed_zero));

        let envelopes = sink.envelopes();
        assert_eq!(envelopes.len(), 2);
        // The adapter reports the all-zero completed call's usage as absent…
        assert_eq!(
            envelopes[1].payload,
            ObservationPayload::ModelCallSettled {
                is_issued: true,
                is_completed: true,
                latency_ns: Some(1_000),
                time_to_first_token_ns: None,
                usage: None,
                record_uuid: None,
            }
        );

        // …and through the reducer the call counts as unknown usage, never
        // zero-filled into the token totals.
        let mut projector = Projector::new(
            RunIdentity {
                run_id: "run-1".to_owned(),
                deployment: None,
            },
            ObservationEpoch(7),
            CapabilityMap::default(),
            Arc::new(FixedClock),
        )
        .expect("the run identity is in bounds");
        for envelope in &envelopes {
            assert_eq!(
                projector.apply(envelope).expect("applies"),
                ApplyOutcome::Applied
            );
        }
        let token_usage = projector.snapshot().aggregates.token_usage;
        assert_eq!(token_usage.calls_known, 0);
        assert_eq!(token_usage.calls_unknown, 1);
        assert_eq!(token_usage.prompt_tokens, 0);
        assert_eq!(token_usage.cached_prompt_tokens, 0);
        assert_eq!(token_usage.completion_tokens, 0);
    }

    #[test]
    fn live_revisions_are_monotone_per_entity_across_mixed_events() {
        let (sink, adapter) = recording_adapter();
        let first = trial(0);
        let second = trial(1);
        adapter.stage(&first, TrialStage::Provision);
        adapter.stage(&second, TrialStage::Provision);
        adapter.admission_paused(true);
        adapter.model_call(&first, ModelCallObservation::default());
        adapter.budget(&second, TrialBudgetObservation::default());
        adapter.stage(&first, TrialStage::Agent);

        let envelopes = sink.envelopes();
        assert_eq!(envelopes.len(), 6);
        let mut last_revision: std::collections::BTreeMap<&EntityId, u64> =
            std::collections::BTreeMap::new();
        for envelope in &envelopes {
            if let Some(previous) =
                last_revision.insert(&envelope.entity_id, envelope.entity_revision.0)
            {
                assert!(
                    envelope.entity_revision.0 > previous,
                    "per-entity revisions must be monotone"
                );
            }
        }
        // Two trials plus the run.
        assert_eq!(last_revision.len(), 3);
    }

    #[test]
    fn a_disabled_sink_is_never_emitted_into() {
        struct DisabledSink;
        impl ObservationSink for DisabledSink {
            fn is_enabled(&self) -> bool {
                false
            }
            fn emit(&self, _draft: EnvelopeDraft) {
                panic!("a disabled sink must not be emitted into");
            }
        }
        let adapter = ObservationAdapter::new(
            Arc::new(DisabledSink),
            "run-1".to_owned(),
            ObservationEpoch(0),
        );
        assert!(!EvalRunProgress::is_enabled(&adapter));
        adapter.replay(
            &[repetition()],
            1,
            &[vec![record(0, 1, opened(0))]],
            &[record(0, 2, opened(1))],
        );
        adapter.appended(1, EvalJournalEvent::Closed { complete: true });
        adapter.stage(&trial(0), TrialStage::Agent);
        adapter.budget(&trial(0), TrialBudgetObservation::default());
        adapter.model_call(&trial(0), ModelCallObservation::default());
        adapter.admission_paused(false);
    }

    #[test]
    fn is_enabled_delegates_to_the_sink() {
        let (_sink, adapter) = recording_adapter();
        assert!(EvalRunProgress::is_enabled(&adapter));
    }

    /// Replayed journal records must not present the suite clock's
    /// process-relative `at_ns` as the observer's receipt time: replayed and
    /// appended envelopes carry the documented unstamped sentinel (0) and the
    /// serving edge stamps receipt time; durable ordering travels in the
    /// journal position.
    #[test]
    fn replayed_records_are_unstamped_so_the_serving_edge_owns_receipt_time() {
        let (sink, adapter) = recording_adapter();
        let history = vec![vec![
            record(0, 123_456, opened(0)),
            record(
                1,
                223_456,
                EvalJournalEvent::TrialStarted {
                    key: trial(0),
                    verify_only: false,
                },
            ),
        ]];
        adapter.replay(&[repetition()], 1, &history, &[]);
        let envelopes = sink.envelopes();
        assert_eq!(envelopes.len(), 1 + 2);
        for envelope in &envelopes[1..] {
            assert_eq!(
                envelope.observed_at_ns, 0,
                "a replayed record's process-relative at_ns is never a \
                 receipt time: the unstamped sentinel rides instead"
            );
        }
        // The durable ordering is fully carried by the journal position.
        assert_eq!(
            envelopes[2].journal,
            Some(JournalPosition {
                generation: 0,
                seq: 1
            })
        );
    }
}
