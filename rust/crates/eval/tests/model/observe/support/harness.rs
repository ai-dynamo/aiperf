// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared deterministic stream builders for the projection fixtures.
//!
//! A [`Stream`] mints envelopes the way the suite adapter and serving edge
//! do: committed envelopes carry the dense journal sequence as their entity
//! revision and their journal position in its own field; provisional
//! envelopes draw revisions from one per-stream live counter. Live envelopes
//! are stamped with the stream's tick, simulating the serving edge's receipt
//! stamping so fixture timestamps stay deterministic.
#![allow(dead_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use aiperf_core::model::agent::stop::ProviderFailureClass;
use aiperf_eval::model::observe::authority::Authority;
use aiperf_eval::model::observe::capability::{Capability, CapabilityMap, CapabilityStatus};
use aiperf_eval::model::observe::envelope::ObservationEnvelope;
use aiperf_eval::model::observe::identity::{
    EntityId, EntityRevision, JournalPosition, ObservationEpoch, RunIdentity, StreamSequence,
};
use aiperf_eval::model::observe::payload::{ObservationPayload, SettledUsage};
use aiperf_eval::model::observe::reducer::{Projector, ProjectorClock};
use aiperf_eval::model::observe::schema::OBSERVE_SCHEMA;
use aiperf_eval::model::report::classification::TrialClassification;
use aiperf_eval::model::report::vocabulary::Authority as ScoreAuthority;
use aiperf_eval::model::wire::trial::identity::RepetitionKey;
use aiperf_eval::model::wire::trial::identity::RunRelativePath;
use aiperf_eval::model::wire::trial::identity::TrialKey;

/// The base receipt time of one stream's first envelope (nanoseconds).
pub const BASE_NS: i64 = 1_700_000_000_000_000_000;

/// A settable injected clock for deterministic projection timestamps.
pub struct TestClock {
    now: AtomicI64,
}

impl TestClock {
    /// A clock pinned at `now`.
    pub fn new(now: i64) -> Arc<Self> {
        Arc::new(Self {
            now: AtomicI64::new(now),
        })
    }

    /// Pins the clock at `now`.
    pub fn set(&self, now: i64) {
        self.now.store(now, Ordering::Relaxed);
    }
}

impl ProjectorClock for TestClock {
    fn now_ns(&self) -> i64 {
        self.now.load(Ordering::Relaxed)
    }
}

/// A capability map advertising the facts this surface provides.
pub fn capabilities() -> CapabilityMap {
    let mut map = CapabilityMap::default();
    map.set(Capability::CommittedLifecycle, CapabilityStatus::Available);
    map.set(Capability::SettledModelCalls, CapabilityStatus::Available);
    map
}

/// A projector over `run_id` at epoch 0 with the test capability map.
pub fn new_projector(run_id: &str, clock: &Arc<TestClock>) -> Projector {
    Projector::new(
        RunIdentity {
            run_id: run_id.to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        capabilities(),
        clock.clone(),
    )
    .expect("test run identities satisfy the identity bounds")
}

/// A repetition key from safe path segments.
pub fn repetition(profile: &str, task: &str, repetition_index: u32) -> RepetitionKey {
    RepetitionKey {
        endpoint_profile_id: profile.to_owned(),
        task_id: task.to_owned(),
        repetition_index,
    }
}

/// A trial key over a repetition.
pub fn trial(repetition: &RepetitionKey, trial_index: u32) -> TrialKey {
    TrialKey {
        repetition: repetition.clone(),
        trial_index,
    }
}

/// The trial entity for a trial key.
pub fn trial_entity(trial: &TrialKey) -> EntityId {
    EntityId::Trial {
        trial: trial.clone(),
    }
}

/// A scored classification under native verified authority.
pub fn scored(passed: bool) -> TrialClassification {
    scored_as(passed, ScoreAuthority::AiperfVerified)
}

/// A scored classification under an explicit score authority.
pub fn scored_as(passed: bool, authority: ScoreAuthority) -> TrialClassification {
    TrialClassification::Scored { passed, authority }
}

/// The trial's terminal payload with a valid run-relative record path.
pub fn finished_payload(
    trial: &TrialKey,
    classification: TrialClassification,
    reward: Option<f64>,
) -> ObservationPayload {
    ObservationPayload::TrialFinished {
        classification,
        reward,
        record: RunRelativePath::new(format!(
            "records/{}/verify-0/verification.json",
            trial.repetition.endpoint_profile_id
        ))
        .expect("test record paths are valid run-relative paths"),
        trajectory_sha256: None,
        stop: None,
        frozen_patch: false,
        session_retire_errors: 0,
    }
}

/// A settled model call payload.
pub fn settled(
    is_issued: bool,
    is_completed: bool,
    usage: Option<SettledUsage>,
) -> ObservationPayload {
    ObservationPayload::ModelCallSettled {
        is_issued,
        is_completed,
        latency_ns: None,
        time_to_first_token_ns: None,
        usage,
        record_uuid: None,
    }
}

/// A known provider-reported usage triple.
pub fn usage(
    prompt_tokens: u64,
    cached_prompt_tokens: u64,
    completion_tokens: u64,
) -> SettledUsage {
    SettledUsage {
        prompt_tokens,
        cached_prompt_tokens,
        completion_tokens,
    }
}

/// A deterministic envelope stream for one run under one epoch.
pub struct Stream {
    run_id: String,
    epoch: ObservationEpoch,
    next_sequence: u64,
    next_live_revision: u64,
    next_observed_at_ns: i64,
}

impl Stream {
    /// A stream for `run_id` under epoch 0.
    pub fn new(run_id: &str) -> Self {
        Self::with_epoch(run_id, 0)
    }

    /// A stream for `run_id` under `epoch`.
    pub fn with_epoch(run_id: &str, epoch: u64) -> Self {
        Self {
            run_id: run_id.to_owned(),
            epoch: ObservationEpoch(epoch),
            next_sequence: 0,
            next_live_revision: 0,
            next_observed_at_ns: BASE_NS,
        }
    }

    fn tick(&mut self) -> i64 {
        let tick = self.next_observed_at_ns;
        self.next_observed_at_ns += 1_000_000;
        tick
    }

    fn build(
        &mut self,
        entity_id: EntityId,
        entity_revision: EntityRevision,
        authority: Authority,
        journal: Option<JournalPosition>,
        payload: ObservationPayload,
    ) -> ObservationEnvelope {
        let envelope = ObservationEnvelope {
            schema: OBSERVE_SCHEMA.to_owned(),
            run_id: self.run_id.clone(),
            observation_epoch: self.epoch,
            stream_sequence: StreamSequence(self.next_sequence),
            entity_id,
            entity_revision,
            authority,
            observed_at_ns: self.tick(),
            producer: None,
            journal,
            payload,
        };
        self.next_sequence += 1;
        envelope
    }

    /// One committed envelope: the dense journal sequence is its entity
    /// revision, its journal position travels in its own field, and its
    /// receipt time is the record's append time.
    pub fn committed(
        &mut self,
        generation: u32,
        seq: u64,
        entity_id: EntityId,
        payload: ObservationPayload,
    ) -> ObservationEnvelope {
        self.build(
            entity_id,
            EntityRevision(seq),
            Authority::CommittedLifecycle,
            Some(JournalPosition { generation, seq }),
            payload,
        )
    }

    /// One provisional envelope with the next live revision, receipt-stamped
    /// as the serving edge would.
    pub fn live(
        &mut self,
        entity_id: EntityId,
        payload: ObservationPayload,
    ) -> ObservationEnvelope {
        let revision = EntityRevision(self.next_live_revision);
        self.next_live_revision += 1;
        self.build(
            entity_id,
            revision,
            Authority::ProvisionalObservation,
            None,
            payload,
        )
    }

    /// The membership seed: synthesized at replay, committed authority, no
    /// journal position.
    pub fn seed(&mut self, repetitions: &[RepetitionKey], concurrency: u32) -> ObservationEnvelope {
        self.build(
            EntityId::Run,
            EntityRevision(0),
            Authority::CommittedLifecycle,
            None,
            ObservationPayload::MembershipSeeded {
                repetitions: repetitions.to_vec(),
                concurrency,
            },
        )
    }

    /// A generation-opened committed record.
    pub fn opened(&mut self, generation: u32, seq: u64) -> ObservationEnvelope {
        self.committed(
            generation,
            seq,
            EntityId::Run,
            ObservationPayload::GenerationOpened {
                generation,
                plan_digest: "plan-digest".to_owned(),
                comparability_key: "comparability-key".to_owned(),
                aiperf: "aiperf 1.0".to_owned(),
            },
        )
    }

    /// A generation-closed committed record.
    pub fn closed(&mut self, generation: u32, seq: u64, complete: bool) -> ObservationEnvelope {
        self.committed(
            generation,
            seq,
            EntityId::Run,
            ObservationPayload::GenerationClosed { complete },
        )
    }

    /// A trial-started committed record.
    pub fn started(
        &mut self,
        generation: u32,
        seq: u64,
        trial: &TrialKey,
        verify_only: bool,
    ) -> ObservationEnvelope {
        self.committed(
            generation,
            seq,
            trial_entity(trial),
            ObservationPayload::TrialStarted { verify_only },
        )
    }

    /// An agent-stage-sealed committed record.
    pub fn sealed(
        &mut self,
        generation: u32,
        seq: u64,
        trial: &TrialKey,
        trajectory_sha256: &str,
    ) -> ObservationEnvelope {
        self.committed(
            generation,
            seq,
            trial_entity(trial),
            ObservationPayload::AgentStageSealed {
                trajectory_sha256: trajectory_sha256.to_owned(),
            },
        )
    }

    /// A trial-finished committed record.
    pub fn finished(
        &mut self,
        generation: u32,
        seq: u64,
        trial: &TrialKey,
        classification: TrialClassification,
        reward: Option<f64>,
    ) -> ObservationEnvelope {
        self.committed(
            generation,
            seq,
            trial_entity(trial),
            finished_payload(trial, classification, reward),
        )
    }

    /// A profile-aborted committed record.
    pub fn profile_aborted(
        &mut self,
        generation: u32,
        seq: u64,
        profile: &str,
        class: ProviderFailureClass,
    ) -> ObservationEnvelope {
        self.committed(
            generation,
            seq,
            EntityId::Profile {
                endpoint_profile_id: profile.to_owned(),
            },
            ObservationPayload::ProfileAborted { class },
        )
    }
}
