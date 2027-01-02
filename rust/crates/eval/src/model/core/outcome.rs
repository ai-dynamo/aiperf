// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared execution, integrity, scoring and observation outcome values.
//!
//! These passive values do not establish grading, completion or resource authority.

/// Integrity classification for one trial.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TrialIntegrity {
    /// Rust established complete authoritative provider, artifact, and evidence facts.
    Valid,
    /// Source or resolved-plan identity was invalid.
    InvalidSource,
    /// The provider did not supply a valid benchmark response.
    InvalidProvider,
    /// Native execution could not establish a trustworthy runtime result.
    InvalidRuntime,
    /// An executing adapter violated its action protocol.
    InvalidProtocol,
    /// Required authoritative evidence was absent or inconsistent.
    InvalidEvidence,
}

/// Terminal execution state independent of trial integrity and score.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TrialExecutionState {
    /// Execution reached its declared terminal output.
    Completed,
    /// Execution reached a terminal failure outcome.
    Failed,
    /// Lifecycle policy stopped execution at a declared truncation boundary.
    Truncated,
    /// Lifecycle policy cancelled execution before a terminal output.
    Cancelled,
}

/// Verifier score availability independent of execution state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TrialScoreState {
    /// The original grading authority selected a finite reward.
    Verified {
        /// Selected reward, including an explicitly declared grading-policy result.
        reward: f64,
    },
    /// No independent evaluator score is available for this trial.
    Unavailable,
}

/// Per-trial score-denominator eligibility under its admitted comparison identity.
/// This is not a whole-run, leaderboard or replay-equivalence claim.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TrialComparability {
    /// The trial belongs in the exact reward-comparison denominator.
    Scored,
    /// The trial is retained as evidence but excluded from reward aggregation.
    Unscored,
}

/// Fidelity authority for the result's execution and observation claims.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TrialFidelity {
    /// Original execution-route provenance was not established.
    Unspecified,
    /// Rust controlled execution and its model decisions.
    NativeControlled,
    /// An opaque external driver completed under bounded external observation.
    ExternallyDriven(ExternalFidelity),
}

/// Fidelity that an externally driven terminal result may report.
///
/// External capture observes an opaque driver but never owns its model decisions;
/// it cannot establish native-controlled execution or complete measurement fidelity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExternalFidelity {
    /// A bounded proxy observed declared HTTP(S) traffic without controlling it.
    ObservedProxy,
    /// Some declared calls were only partially observable.
    Partial,
    /// No call was observed or at least one call bypassed observation.
    Missing,
}
