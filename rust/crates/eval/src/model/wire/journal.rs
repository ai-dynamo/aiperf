// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `aiperf.eval.journal/1` record vocabulary: the committed event type the
//! journal owner appends and the wire observation plane admits against. The
//! journal's append/reopen I/O lives in `aiperf-eval-runs`'s `journal` module
//! (`aiperf-eval-runs::journal`).
//!
//! Temporary model-tier host pending the planned `eval-model` fold.

use crate::model::report::classification::TrialClassification;
use aiperf_core::model::agent::stop::ProviderFailureClass;
use serde::{Deserialize, Serialize};

use crate::model::wire::retry::RetryCause;
use crate::model::wire::trial::identity::{RunRelativePath, TrialKey};

/// The journal schema tag, carried by every generation's `Opened` record.
pub const JOURNAL_SCHEMA: &str = "aiperf.eval.journal/1";

/// One journal event.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum EvalJournalEvent {
    /// The first record of every generation.
    Opened {
        /// Always [`JOURNAL_SCHEMA`].
        schema: String,
        /// The generation (0 for `eval run`; regrades count up).
        generation: u32,
        /// The digest of the run's `plan.json`.
        plan_digest: String,
        /// The run's comparability key.
        comparability_key: String,
        /// The AIPerf version writing this generation.
        aiperf: String,
    },
    /// An execution of `key` was admitted (provision begins next).
    TrialStarted {
        /// The trial.
        key: TrialKey,
        /// Whether only Verify runs (a verify-only retry, a resumed frozen
        /// trial, or a regrade).
        verify_only: bool,
    },
    /// The agent stage of `key` settled: the trial's evidence (records,
    /// any frozen patch, the sealed trajectory) is durable while
    /// verification has not necessarily run. A run interrupted between agent
    /// completion and verification can lack `TrialFinished`; this record
    /// is the trial's durable seal in that window and carries the same
    /// trajectory digest `TrialFinished` repeats. Written only when the
    /// trial sealed a trajectory.
    AgentStageSealed {
        /// The trial.
        key: TrialKey,
        /// Lowercase hex SHA-256 of the trial's `trajectory.jsonl`.
        trajectory_sha256: String,
    },
    /// An execution of `key` reached its terminal. A later `TrialFinished`
    /// for the same key (a verify-only rerun) supersedes it.
    TrialFinished {
        /// The trial.
        key: TrialKey,
        /// The execution's classification.
        classification: TrialClassification,
        /// The verified reward, when the classification is scored.
        #[serde(serialize_with = "crate::model::wire::trial::record::serialize_optional_reward")]
        reward: Option<f64>,
        /// The execution record (`…/verify-<n>/verification.json`).
        record: RunRelativePath,
        /// The trial's trajectory digest, when a trajectory was written.
        trajectory_sha256: Option<String>,
        /// Why the agent session stopped, when the agent ran (the report's
        /// stop-reason histogram and the retry decision read it).
        stop: Option<aiperf_core::model::agent::stop::AgentStopReason>,
        /// Whether the trial holds a persisted frozen patch (a verifier
        /// fault then reruns Verify only).
        frozen_patch: bool,
        /// Session retirement faults the trial's request plane recorded
        /// (any marks the run incomplete).
        session_retire_errors: u64,
    },
    /// The trial of `key` will be retried: Verify only on `key`'s frozen
    /// patch, or a new trial.
    TrialRetry {
        /// The trial whose execution failed.
        key: TrialKey,
        /// Why.
        cause: RetryCause,
        /// Whether only Verify reruns.
        verify_only: bool,
    },
    /// Actual session evidence was published for an authored step, including
    /// an Agent that terminated before freeze. This grants no seal or grade.
    StepAgentRecorded {
        /// Original admitted step identity.
        step: crate::model::wire::step::identity::StepKey,
        /// Original per-step session publication, beneath held trial custody.
        record: RunRelativePath,
    },
    /// One authored step of an in-flight multi-step trial froze its
    /// declared artifacts under this original seal; the step's verification
    /// has not necessarily run. The seal proves the original freeze only —
    /// it is not closure, not Shared live-state grading authority and never
    /// a workspace checkpoint. Written only for authored multi-step
    /// trials.
    StepSealed {
        /// The sealed step and its original seal.
        seal: crate::model::wire::step::identity::StepSealRecord,
    },
    /// One authored step's verification settled and the step closed. A
    /// parent reward is committed only after every required step closes;
    /// partial closures stay diagnostic — never extra trials, scores,
    /// exclusions or denominators.
    StepClosed {
        /// The closed step and its outcome.
        closure: crate::model::wire::step::identity::StepClosureRecord,
    },
    /// A profile's first model call failed on credentials or the model
    /// name: its remaining trials are not admitted. A profile
    /// carries at most one `ProfileAborted` across all generations: progress
    /// validation refuses a repeat, so a regrade absorbs the earlier
    /// generations' aborts (and the served marks and auth streaks behind
    /// them) and never journals a second one — its verify-only terminals
    /// carry the original agent stop and would otherwise re-arm it.
    ProfileAborted {
        /// The aborted endpoint profile.
        endpoint_profile_id: String,
        /// The failure class (`auth` or `model_not_found`).
        class: ProviderFailureClass,
    },
    /// The generation closed. `complete` is false when any trial ended
    /// unscored by infrastructure, was never run (an aborted profile), or a
    /// session retirement error was recorded.
    Closed {
        /// Whether every trial reached a non-infrastructure terminal.
        complete: bool,
    },
}

impl EvalJournalEvent {
    /// This record's own snake-case `kind` tag, exactly as the journal's
    /// serde tagging writes it. Kept beside the enum so a new variant cannot
    /// land without its tag being named here.
    #[must_use]
    pub const fn kind_tag(&self) -> &'static str {
        match self {
            Self::Opened { .. } => "opened",
            Self::TrialStarted { .. } => "trial_started",
            Self::AgentStageSealed { .. } => "agent_stage_sealed",
            Self::TrialFinished { .. } => "trial_finished",
            Self::TrialRetry { .. } => "trial_retry",
            Self::StepAgentRecorded { .. } => "step_agent_recorded",
            Self::StepSealed { .. } => "step_sealed",
            Self::StepClosed { .. } => "step_closed",
            Self::ProfileAborted { .. } => "profile_aborted",
            Self::Closed { .. } => "closed",
        }
    }
}
