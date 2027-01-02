// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host-supplied evaluation inputs: the suite plan once it is known, then
//! ordered lifecycle events and coalescable live activity. Hosts translate
//! their journal and live observations into these types; the page only
//! derives counts and lays them out.

/// One-command preparation and execution steps, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PrepPhase {
    /// Resolve the pinned dataset reference.
    Resolve,
    /// Acquire and verify task sources.
    Sources,
    /// Probe the endpoint outside scoring.
    Preflight,
    /// Prepare the selected images.
    Images,
    /// Run the reference solutions (task eligibility).
    Eligibility,
    /// Scored trials on the journaled scheduler.
    Trials,
    /// Assemble the report.
    Report,
}

impl PrepPhase {
    /// Every step, in order.
    pub const ALL: [Self; 7] = [
        Self::Resolve,
        Self::Sources,
        Self::Preflight,
        Self::Images,
        Self::Eligibility,
        Self::Trials,
        Self::Report,
    ];

    /// Display label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Resolve => "resolve",
            Self::Sources => "sources",
            Self::Preflight => "preflight",
            Self::Images => "images",
            Self::Eligibility => "eligibility",
            Self::Trials => "trials",
            Self::Report => "report",
        }
    }
}

/// One planned repetition: a task repetition against one endpoint profile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepetitionPlanRow {
    /// Task name.
    pub task: String,
    /// Index into [`EvalPlan::profiles`].
    pub profile: usize,
    /// Zero-based repetition.
    pub repetition: u32,
}

/// The suite as planned.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EvalPlan {
    /// Endpoint profile labels, in plan order.
    pub profiles: Vec<String>,
    /// Every planned repetition, in plan order.
    pub repetitions: Vec<RepetitionPlanRow>,
    /// Configured trial concurrency.
    pub concurrency: usize,
    /// Retained prior-generation grades only (a regrade): no new agent work.
    pub is_regrade: bool,
}

/// A trial's location within one TUI plan, not an execution identity.
///
/// Hosts project the owning eval `TrialKey` into this display-only coordinate;
/// the vector offset has no meaning outside the current [`EvalPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TrialRowLocation {
    /// Local vector offset into [`EvalPlan::repetitions`], never a task or trial ID.
    pub repetition_row_index: usize,
    /// Zero-based trial index within that repetition row.
    pub trial_index: u32,
}

/// Where a live trial is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    /// Image and agent environment open.
    Provision,
    /// The agent session.
    Agent,
    /// The reference solution in place of the agent.
    Oracle,
    /// Patch capture.
    Freeze,
    /// Verification.
    Verify,
    /// Environment close.
    Teardown,
}

impl Stage {
    /// Display label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Provision => "provision",
            Self::Agent => "agent",
            Self::Oracle => "oracle",
            Self::Freeze => "freeze",
            Self::Verify => "verify",
            Self::Teardown => "teardown",
        }
    }
}

/// How a trial was classified.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Scored and passed.
    Passed,
    /// Scored and not passed.
    Failed,
    /// Excluded from the denominator, with why.
    Excluded(String),
    /// Counted without a score, with why.
    Unscored(String),
    /// Failed on infrastructure, with the cause.
    Infrastructure(String),
    /// The harness broke, with the code.
    HarnessFault(String),
}

impl Outcome {
    /// Whether the trial carries a pass/fail score.
    #[must_use]
    pub const fn is_scored(&self) -> bool {
        matches!(self, Self::Passed | Self::Failed)
    }

    /// Short display label.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::Passed => "passed",
            Self::Failed => "failed",
            Self::Excluded(_) => "excluded",
            Self::Unscored(_) => "unscored",
            Self::Infrastructure(_) => "infra",
            Self::HarnessFault(_) => "harness",
        }
    }

    /// The reason detail, when the classification carries one.
    #[must_use]
    pub fn detail(&self) -> Option<&str> {
        match self {
            Self::Passed | Self::Failed => None,
            Self::Excluded(why)
            | Self::Unscored(why)
            | Self::Infrastructure(why)
            | Self::HarnessFault(why) => Some(why),
        }
    }
}

/// A trial was admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrialStart {
    /// The trial.
    pub at: TrialRowLocation,
    /// It reruns verification over a frozen patch only.
    pub is_verify_only: bool,
    /// Replayed from an earlier pass's journal (no live timing).
    pub is_replayed: bool,
}

/// A trial reached its terminal classification.
#[derive(Clone, Debug, PartialEq)]
pub struct TrialEnd {
    /// The trial.
    pub at: TrialRowLocation,
    /// Its classification.
    pub outcome: Outcome,
    /// The verified reward, when scored.
    pub reward: Option<f64>,
    /// Why the agent stopped, when it ran.
    pub stop: Option<String>,
    /// Replayed from an earlier pass's journal (no live timing).
    pub is_replayed: bool,
}

/// Cumulative live model-request activity of one trial. Each sample
/// supersedes the previous one, so a host may coalesce them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Activity {
    /// Completed model calls.
    pub calls: u32,
    /// Calls that failed.
    pub failed_calls: u32,
    /// Prompt tokens reported so far.
    pub input_tokens: u64,
    /// Completion tokens reported so far.
    pub output_tokens: u64,
    /// The latest call's latency in seconds.
    pub last_latency_s: Option<f64>,
}

/// One trial's budgets, reported when its agent session opens.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Budget {
    /// Model-call ceiling.
    pub model_calls: Option<u32>,
    /// Agent wall budget in seconds (provisioning counts against it).
    pub wall_s: Option<f64>,
}

/// Image preparation progress (cumulative).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageProgress {
    /// Tasks whose image is settled.
    pub settled: usize,
    /// Of those, reused without work.
    pub reused: usize,
    /// Of those, failed.
    pub failed: usize,
    /// Tasks in the pool.
    pub total: usize,
}

/// Source acquisition progress (cumulative).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SourcesProgress {
    /// Selected members settled (cache hit or downloaded).
    pub completed: usize,
    /// Selected package members to acquire.
    pub total: usize,
}

/// A retry decision for a finished trial.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Retry {
    /// The trial being retried.
    pub at: TrialRowLocation,
    /// Why.
    pub cause: String,
    /// The retry reruns verification only.
    pub is_verify_only: bool,
}

/// One ordered evaluation event.
#[derive(Clone, Debug, PartialEq)]
pub enum EvalEvent {
    /// Who and what is being evaluated (`swebench-verified · gpt-x · aiperf-shell`).
    Subtitle(String),
    /// A preparation or execution step started.
    Phase(PrepPhase),
    /// Source acquisition advanced.
    Sources(SourcesProgress),
    /// Image preparation advanced.
    Images(ImageProgress),
    /// The suite plan; resets trial state.
    Plan(EvalPlan),
    /// A trial was admitted.
    Started(TrialStart),
    /// A live trial entered a stage.
    Stage(TrialRowLocation, Stage),
    /// A live trial's budgets.
    Budget(TrialRowLocation, Budget),
    /// A live trial's cumulative model activity.
    Activity(TrialRowLocation, Activity),
    /// A trial finished.
    Finished(TrialEnd),
    /// A finished trial will be retried.
    Retry(Retry),
    /// An endpoint profile stopped admitting work.
    ProfileAborted {
        /// Index into [`EvalPlan::profiles`].
        profile: usize,
        /// Why.
        reason: String,
    },
    /// The admission breaker paused (`true`) or resumed new trials.
    AdmissionPaused(bool),
    /// The journal closed.
    Closed {
        /// Every trial reached a terminal.
        is_complete: bool,
    },
    /// Live presentation stopped trusting its inputs.
    Unavailable(String),
}

impl EvalEvent {
    /// Whether a later event of the same kind fully supersedes this one, so a
    /// bounded inbox may drop it under backlog.
    #[must_use]
    pub const fn is_coalescable(&self) -> bool {
        matches!(
            self,
            Self::Activity(..) | Self::Sources(_) | Self::Images(_)
        )
    }
}
