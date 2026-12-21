// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `aiperf.eval.report/2` run report: the Shareable per-run
//! document `aiperf eval report` writes as `report.json` / `report.md`,
//! aggregated from the reader's validated public rows.
//!
//! Pure and deterministic: `BTreeMap` ordering everywhere, pinned float
//! rendering in the Markdown form, and no paths, endpoint URLs, model names,
//! credential names, or raw private task identities — the reader passes
//! display ids only (a public id, or the keyed hash of a private one). The
//! pinned semantics (counts, pass estimators, histogram shapes, the
//! eligibility fallback) remain fixed.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::model::report::classification::TrialClassification;
use crate::model::report::vocabulary::task_noun;

/// The report document's schema tag.
pub const REPORT_SCHEMA: &str = "aiperf.eval.report/2";

/// The fixed caveats every report and comparison prints: the
/// contamination caveat and the relative-evidence label. The fidelity
/// label is dynamic — [`fidelity_caveat`]; a static fidelity claim on
/// Shareable output would assert a posture the run may not have used.
pub const CAVEATS: [&str; 2] = [
    "contamination: training-data contamination of the model under test is not ruled out by this tool; treat absolute scores with care",
    "relative evidence: scores are relative A/B evidence under the recorded task and agent policy, not leaderboard-comparable results",
];

/// One run's recorded verification posture (`None` when the run
/// predates the recorded field — the seed shape).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FidelityPosture {
    /// Recorded verification mode or explicit Separate declared-artifact authority.
    pub verify: Option<String>,
}

impl FidelityPosture {
    /// Reads the verification posture from a plan's comparability document
    /// (`verify`; "unknown" reads as unrecorded).
    #[must_use]
    pub fn from_comparability(comparability: &BTreeMap<String, String>) -> Self {
        Self {
            verify: comparability
                .get("verify")
                .filter(|label| label.as_str() != "unknown")
                .cloned(),
        }
    }
}

/// The fidelity caveat's whole-run standing: the one thing neither verify
/// mode claims, printed on every posture.
const NO_LEADERBOARD: &str = "whole-run/leaderboard comparability is not claimed";

/// The fidelity caveat, derived from the run's actual recorded
/// verification posture — a run that predates the recorded field says so
/// rather than claiming a posture. For a task that declares no separate
/// verifier environment, `in_place` is Harbor's default SHARED verifier
/// topology (`resolve_task_verifier_mode` defaults to SHARED), so the
/// grader's exposure to agent state matches stock Harbor; `fresh_verify`
/// is stronger isolation than that default. Neither mode claims
/// whole-run/leaderboard comparability.
#[must_use]
pub fn fidelity_caveat(posture: &FidelityPosture) -> String {
    if posture.verify.is_none() {
        return format!("fidelity: verify posture unrecorded; {NO_LEADERBOARD}");
    }
    let verify = match posture.verify.as_deref() {
        // The comparability document carries the serialized VerifyMode
        // spelling; the caveat prints the record's fidelity label.
        Some("authored") => "authored Harbor mode (shared agent state, or a separate verifier consuming declared artifacts, as selected by the task)".to_owned(),
        Some("fresh") => "fresh_verify (a new container plus git apply --index, stronger isolation than Harbor's default SHARED verifier topology)".to_owned(),
        Some("in_place") => "in_place (the agent's own container, Harbor's default SHARED verifier topology for tasks that declare no separate verifier environment); the grader's exposure to agent state matches Harbor's default for those tasks".to_owned(),
        Some("separate_declared_artifacts") => "a separate verifier consuming declared artifacts, without an implicit Git replay".to_owned(),
        Some(other) => other.to_owned(),
        None => "unrecorded".to_owned(),
    };
    format!("fidelity: verification is {verify}; {NO_LEADERBOARD}")
}

/// The comparison's fidelity caveat: the shared posture when the arms
/// record the same one (the comparability gate enforces it unless waived),
/// both postures named when they differ under a waiver.
#[must_use]
pub fn fidelity_caveat_pair(a: &FidelityPosture, b: &FidelityPosture) -> String {
    if a == b {
        return fidelity_caveat(a);
    }
    fn compact(posture: &FidelityPosture) -> String {
        // The serialized VerifyMode spelling prints as the record's label.
        let verify = match posture.verify.as_deref() {
            Some("fresh") => "fresh_verify",
            Some("separate_declared_artifacts") => "separate verifier / declared artifacts",
            Some(other) => other,
            None => "unrecorded",
        };
        format!("verification {verify}")
    }
    format!(
        "fidelity: the arms differ (A: {}; B: {}); {NO_LEADERBOARD} for either arm",
        compact(a),
        compact(b)
    )
}

/// One repetition's terminal outcome in a report row: the public projection
/// of the trial's classification, reward, stop and counters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RepetitionRow {
    /// The classification's `kind` label (`scored`, `excluded`, `unscored`,
    /// `infrastructure_failed`, `harness_fault`).
    pub classification: String,
    /// The exclusion/unscored reason or infrastructure cause label, when the
    /// classification carries one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Whether the repetition passed, when it was scored.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub passed: Option<bool>,
    /// The retained finite reward, when it was scored.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reward: Option<f64>,
    /// The agent stop's kind label, when the agent ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<String>,
    /// The limit kind, when the stop was a limit stop.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limit: Option<String>,
    /// The model calls the repetition used (the turns-to-submit histogram's
    /// input), when the agent ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_calls: Option<u32>,
    /// The format errors the repetition observed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format_errors: Option<u32>,
}

/// One task's report row: its display identity (public id or keyed hash),
/// its breakdown label, and one entry per recorded repetition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReportTaskRow {
    /// The display id: the public task id, or the private id's keyed hash.
    pub task: String,
    /// The repository breakdown label (`unknown` when not derivable).
    pub repo: String,
    /// The eligibility verdict (`None`: no `eligibility.json` in the run).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eligible: Option<bool>,
    /// The ineligibility reason, when the task is marked ineligible.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ineligible_reason: Option<String>,
    /// The recorded repetitions, in repetition order.
    pub repetitions: Vec<RepetitionRow>,
}

/// The run's recorded completeness, as an explicit three-state.
///
/// "No lifecycle record" is not "complete": a run whose completeness is
/// genuinely unknown is not read as a finished one. Unknown is not affirmative
/// completion: it is its own state, and [`ProfileReport::complete`] is `true`
/// only for [`RunCompletion::Complete`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunCompletion {
    /// The run recorded a clean close and no task was consumed by an
    /// infrastructure or harness fault.
    Complete,
    /// The run recorded an incomplete close, or a fault consumed a task.
    Incomplete,
    /// No lifecycle record establishes either outcome. Never read as
    /// complete, and distinct from an affirmative incomplete close.
    Unknown,
}

impl RunCompletion {
    /// The report's printed completion label. Unknown prints distinctly from
    /// an affirmative incomplete close: both are `complete: false`, but only
    /// one is established.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Complete => "complete: true",
            Self::Incomplete => "complete: false",
            Self::Unknown => "complete: false (completion unknown)",
        }
    }
}

/// The per-profile aggregate report. Published `aiperf.eval.report/1` reports
/// without a three-state completion retain their recorded `complete` verdict on read.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "ProfileReportWire")]
pub struct ProfileReport {
    /// M: the eligible task count (plan tasks when no `eligibility.json`).
    pub eligible: usize,
    /// Where `eligible` came from: `eligibility.json` or `plan`.
    pub eligibility_source: String,
    /// N: eligible tasks whose pass fraction reached the 0.5 threshold.
    pub passed: usize,
    /// k: eligible tasks excluded from native scored/pass-fail denominators.
    pub excluded: usize,
    /// v: eligible tasks with valid evidence but no score.
    pub unscored: usize,
    /// u: eligible tasks consumed by infrastructure failures.
    pub infrastructure_failed: usize,
    /// h: eligible tasks consumed by harness faults (genuine invariant
    /// breaks; folded into neither u nor k).
    pub harness_faults: usize,
    /// `false` when u > 0, h > 0, or the run did not affirmatively close
    /// clean. Derived from [`Self::completion`]: `true` only for
    /// [`RunCompletion::Complete`], so an unknown run never reads complete.
    /// The fallback does not establish an observed clean close: classified
    /// faults still make the report incomplete, including a missing eligible
    /// planned task.
    pub complete: bool,
    /// The three-state completeness `complete` is derived from. Unknown is
    /// distinct from an affirmative incomplete close.
    pub completion: RunCompletion,
    /// pass@1: the mean per-task pass fraction over eligible scored tasks,
    /// with its over-tasks standard error.
    pub pass_at_1: PassEstimate,
    /// Unbiased pass@k over eligible scored tasks with at least k scored
    /// repetitions.
    pub pass_at_k: PassAtK,
    /// pass^k over eligible scored tasks with at least k scored repetitions.
    pub pass_pow_k: PassAtK,
    /// Eligible excluded tasks and their reasons.
    pub excluded_tasks: Vec<TaskReason>,
    /// Eligible unscored tasks and their reasons.
    pub unscored_tasks: Vec<TaskReason>,
    /// Eligible infrastructure-failed tasks and their causes.
    pub infrastructure_failed_tasks: Vec<TaskReason>,
    /// Eligible harness-faulted tasks and their fault codes.
    pub harness_fault_tasks: Vec<TaskReason>,
    /// Ineligible tasks and their reasons (empty without `eligibility.json`).
    pub ineligible_tasks: Vec<TaskReason>,
    /// The pass breakdown by repository over eligible scored tasks.
    pub by_repo: BTreeMap<String, BreakdownRow>,
    /// Repetition counts by agent stop kind over all recorded repetitions,
    /// including those of ineligible tasks (eligibility bounds the scored
    /// denominators, not the operational histograms).
    pub stop_reason_histogram: BTreeMap<String, u64>,
    /// Submitted repetitions by exact model-call count over all recorded
    /// repetitions, including those of ineligible tasks. A submitted
    /// repetition whose counters are unknown is absent from this histogram
    /// (and from the format-error denominator), so the histogram's total can
    /// be smaller than the `submitted` entry of
    /// [`Self::stop_reason_histogram`]; the report does not say by how much.
    pub turns_to_submit_histogram: BTreeMap<u32, u64>,
    /// Format errors per model call over all recorded repetitions, including
    /// those of ineligible tasks: an ineligible task still made model calls,
    /// so excluding its errors would omit them from the operational
    /// population the rate measures.
    pub format_error_rate: RateRow,
    /// Limit stops per recorded repetition over all recorded repetitions,
    /// including those of ineligible tasks, by limit kind.
    pub limit_hit_rate: LimitRateRow,
    /// The per-task rows, in the reader's raw-id order.
    pub tasks: Vec<ReportTaskRow>,
}

/// Published profile wire contract. `completion` is absent only in a published
/// v1 report, which derives it from `complete`; a current v2 profile must carry
/// it. Every other field and unknown-field refusal remains unchanged. This is
/// an external artifact decoder, not a Rust API shim.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProfileReportWire {
    eligible: usize,
    eligibility_source: String,
    passed: usize,
    excluded: usize,
    unscored: usize,
    infrastructure_failed: usize,
    harness_faults: usize,
    complete: bool,
    completion: Option<RunCompletion>,
    pass_at_1: PassEstimate,
    pass_at_k: PassAtK,
    pass_pow_k: PassAtK,
    excluded_tasks: Vec<TaskReason>,
    unscored_tasks: Vec<TaskReason>,
    infrastructure_failed_tasks: Vec<TaskReason>,
    harness_fault_tasks: Vec<TaskReason>,
    ineligible_tasks: Vec<TaskReason>,
    by_repo: BTreeMap<String, BreakdownRow>,
    stop_reason_histogram: BTreeMap<String, u64>,
    turns_to_submit_histogram: BTreeMap<u32, u64>,
    format_error_rate: RateRow,
    limit_hit_rate: LimitRateRow,
    tasks: Vec<ReportTaskRow>,
}

impl TryFrom<ProfileReportWire> for ProfileReport {
    type Error = &'static str;

    /// A profile decoded outside a report document carries no schema context,
    /// so it takes the current shape: `completion` is required. Only
    /// [`ProfileReport::from_wire`] with `v1_schema` derives it from `complete`,
    /// and only for a published v1 report.
    fn try_from(wire: ProfileReportWire) -> Result<Self, Self::Error> {
        Self::from_wire(wire, false)
    }
}

impl ProfileReport {
    /// Decodes one profile. `v1_schema` is true only for a published
    /// `aiperf.eval.report/1` document, whose profiles predate `completion`:
    /// their recorded `complete` boolean derives the state unchanged. A v2
    /// document that lost the field is refused rather than silently
    /// normalized, so a trimmed or hand-edited current report cannot read as
    /// a state it never recorded.
    fn from_wire(wire: ProfileReportWire, v1_schema: bool) -> Result<Self, &'static str> {
        let completion = match wire.completion {
            Some(completion) => completion,
            None if v1_schema => {
                if wire.complete {
                    RunCompletion::Complete
                } else {
                    RunCompletion::Incomplete
                }
            }
            None => return Err("report profile is missing completion"),
        };
        if wire.complete != (completion == RunCompletion::Complete) {
            return Err("report complete contradicts completion");
        }
        Ok(Self {
            eligible: wire.eligible,
            eligibility_source: wire.eligibility_source,
            passed: wire.passed,
            excluded: wire.excluded,
            unscored: wire.unscored,
            infrastructure_failed: wire.infrastructure_failed,
            harness_faults: wire.harness_faults,
            complete: wire.complete,
            completion,
            pass_at_1: wire.pass_at_1,
            pass_at_k: wire.pass_at_k,
            pass_pow_k: wire.pass_pow_k,
            excluded_tasks: wire.excluded_tasks,
            unscored_tasks: wire.unscored_tasks,
            infrastructure_failed_tasks: wire.infrastructure_failed_tasks,
            harness_fault_tasks: wire.harness_fault_tasks,
            ineligible_tasks: wire.ineligible_tasks,
            by_repo: wire.by_repo,
            stop_reason_histogram: wire.stop_reason_histogram,
            turns_to_submit_histogram: wire.turns_to_submit_histogram,
            format_error_rate: wire.format_error_rate,
            limit_hit_rate: wire.limit_hit_rate,
            tasks: wire.tasks,
        })
    }
}

/// A point estimate with its standard error and task count.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PassEstimate {
    /// The estimate, absent when no task has scored coverage: an estimator
    /// over zero tasks has no value, and `0.0` would read as a measured zero.
    pub estimate: Option<f64>,
    /// The over-tasks standard error, absent when fewer than two tasks
    /// contribute (the sample standard deviation needs `n − 1 > 0`); an
    /// undefined standard error is never printed as a zero-width interval.
    pub standard_error: Option<f64>,
    /// The tasks the estimate covers.
    pub tasks: usize,
}

/// A pass@k / pass^k estimate.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PassAtK {
    /// k (the run's configured repetitions).
    pub k: u32,
    /// The estimate, absent when no task has at least k scored repetitions.
    pub estimate: Option<f64>,
    /// The tasks the estimate covers (the rest had fewer than k scored
    /// repetitions and are excluded from this estimator only).
    pub tasks: usize,
}

/// A task listed with its reason.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskReason {
    /// The display id.
    pub task: String,
    /// The reason label.
    pub reason: String,
}

/// One breakdown bucket.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BreakdownRow {
    /// The bucket's eligible scored tasks.
    pub tasks: usize,
    /// The bucket's passed tasks (pass fraction ≥ 0.5).
    pub passed: usize,
    /// The bucket's mean per-task pass fraction.
    pub pass_at_1: f64,
}

/// A numerator/denominator rate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RateRow {
    /// The numerator (format errors).
    pub numerator: u64,
    /// The denominator (model calls over all recorded repetitions, including
    /// those of ineligible tasks). A recorded repetition whose counters are
    /// unknown contributes neither errors nor calls, so the rate covers the
    /// measured repetitions alone. The report carries no count of the
    /// unknown-counter repetitions, so a run whose trials partly lack
    /// counters prints a rate over a smaller population than its repetition
    /// count suggests.
    pub denominator: u64,
    /// `numerator / denominator` (`None` — rendered absent — when the
    /// denominator is 0: an absent model never produces a meaningful rate).
    pub rate: Option<f64>,
}

/// The limit-hit rate with its per-kind breakdown.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LimitRateRow {
    /// Limit-stopped repetitions.
    pub numerator: u64,
    /// All recorded repetitions, including those of ineligible tasks (a
    /// never-run repetition is not recorded).
    pub denominator: u64,
    /// `numerator / denominator` (`None` — rendered absent — when the
    /// denominator is 0).
    pub rate: Option<f64>,
    /// Limit stops by limit kind.
    pub by_limit: BTreeMap<String, u64>,
}

/// The whole run report. Decoding a published v1 report preserves its recorded
/// verdicts and normalizes the in-memory document to the current schema.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RunReportWire")]
pub struct RunReport {
    /// Always [`REPORT_SCHEMA`].
    pub schema: String,
    /// The AIPerf version that generated the report.
    pub aiperf: String,
    /// The pinned caveats.
    pub caveats: Vec<String>,
    /// The per-profile aggregates, keyed by endpoint profile id (a
    /// user-chosen, shareable label; an accepted tradeoff).
    pub profiles: BTreeMap<String, ProfileReport>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RunReportWire {
    schema: String,
    aiperf: String,
    caveats: Vec<String>,
    // Decoded here, not through `ProfileReport`'s own decoder, because the
    // schema tag is what decides whether an absent `completion` is a
    // published-v1 document or a current profile that lost a recorded state.
    profiles: BTreeMap<String, ProfileReportWire>,
}

impl TryFrom<RunReportWire> for RunReport {
    type Error = &'static str;

    fn try_from(wire: RunReportWire) -> Result<Self, Self::Error> {
        if wire.schema != REPORT_SCHEMA && wire.schema != "aiperf.eval.report/1" {
            return Err("unknown eval report schema");
        }
        let v1_schema = wire.schema == "aiperf.eval.report/1";
        let profiles = wire
            .profiles
            .into_iter()
            .map(|(id, profile)| Ok((id, ProfileReport::from_wire(profile, v1_schema)?)))
            .collect::<Result<BTreeMap<_, _>, &'static str>>()?;
        Ok(Self {
            schema: REPORT_SCHEMA.to_owned(),
            aiperf: wire.aiperf,
            caveats: wire.caveats,
            profiles,
        })
    }
}

/// The reader's per-profile input: the rows plus the run-level inputs the
/// aggregate needs.
pub struct ProfileInput {
    /// The configured repetitions per task (pass@k's k); 1 when the plan
    /// carries no `run.repetitions`.
    pub configured_repetitions: u32,
    /// The run-level completeness input, an explicit three-state: the suite
    /// journal's `Closed.complete` when a journal exists, the direct-terminal
    /// route's validated closure disposition, or the seed route's trial
    /// lifecycle (`Some(true)` only when a recorded trial closed without a
    /// recorded cancellation stop — an operator signal or an agent-internal
    /// cancellation such as a phase end, which the trial classifier also
    /// excludes as cancelled). `None` is genuinely unknown — no record
    /// establishes either outcome — and aggregates to
    /// [`RunCompletion::Unknown`], never to complete.
    ///
    /// For an existing newest journal generation this is
    /// `Some(!torn_tail && newest_closed_complete.unwrap_or(false))`: no
    /// `Closed` or a torn tail is incomplete, even if an earlier close was
    /// clean. A missing journal becomes `Some(false)` for a suite only when
    /// `has_archival_dataset_projection` is false: the archival discriminator
    /// checks the recorded Harbor projection's absent acquisition fields. An
    /// imported archival plan's absent journal is *inapplicable* rather than
    /// unknown, so the report bridge projects it to `Some(true)`
    /// before it reaches this input.
    pub journal_complete: Option<bool>,
    /// Where the eligibility verdicts came from (`eligibility.json` when the
    /// run carries one, `plan` otherwise).
    pub eligibility_source: String,
    /// The tasks in the reader's raw-id order.
    pub tasks: Vec<ReportTaskRow>,
}

/// A task's level outcome under the pinned task-level rule: a task with at
/// least one scored repetition is scored; otherwise it takes the most severe
/// of its repetitions' classifications in the order harness fault >
/// infrastructure failure > excluded > unscored, with the first-seen reason
/// in repetition order. A repetition the suite planned but never ran carries
/// the reader's `not_run` reason and counts as an infrastructure failure.
enum TaskLevel {
    /// At least one repetition scored.
    Scored,
    /// A harness invariant broke.
    HarnessFault(String),
    /// Infrastructure consumed the task.
    InfrastructureFailed(String),
    /// Excluded from every denominator.
    Excluded(String),
    /// Valid evidence without a score.
    Unscored(String),
    /// No recorded repetition (defensive; readers always record one).
    Empty,
}

/// Resolves one task's level outcome.
fn task_level(row: &ReportTaskRow) -> TaskLevel {
    let mut level = TaskLevel::Empty;
    for rep in &row.repetitions {
        let reason = || {
            rep.reason
                .clone()
                .unwrap_or_else(|| rep.classification.clone())
        };
        match rep.classification.as_str() {
            "scored" => return TaskLevel::Scored,
            "harness_fault" => {
                if matches!(
                    level,
                    TaskLevel::Empty
                        | TaskLevel::Unscored(_)
                        | TaskLevel::Excluded(_)
                        | TaskLevel::InfrastructureFailed(_)
                ) {
                    level = TaskLevel::HarnessFault(reason());
                }
            }
            "infrastructure_failed" => {
                if matches!(
                    level,
                    TaskLevel::Empty | TaskLevel::Unscored(_) | TaskLevel::Excluded(_)
                ) {
                    level = TaskLevel::InfrastructureFailed(reason());
                }
            }
            "excluded" => {
                if matches!(level, TaskLevel::Empty | TaskLevel::Unscored(_)) {
                    level = TaskLevel::Excluded(reason());
                }
            }
            "unscored" => {
                if matches!(level, TaskLevel::Empty) {
                    level = TaskLevel::Unscored(reason());
                }
            }
            _ => {}
        }
    }
    level
}

/// One task's pass aggregates over its scored repetitions.
struct TaskPass {
    scored: usize,
    passed: usize,
}

/// One task's pass aggregates: `None` when nothing was scored.
fn task_pass(row: &ReportTaskRow) -> Option<TaskPass> {
    let scored: Vec<bool> = row
        .repetitions
        .iter()
        .filter_map(|rep| rep.passed)
        .collect();
    (!scored.is_empty()).then(|| TaskPass {
        scored: scored.len(),
        passed: scored.iter().filter(|passed| **passed).count(),
    })
}

/// The unbiased pass@k estimator for one task: `1 − C(n−c, k)/C(n, k)`.
fn unbiased_pass_at_k(scored: usize, passed: usize, k: u32) -> Option<f64> {
    let n = scored as u64;
    let c = passed as u64;
    let k = u64::from(k);
    if n < k || k == 0 {
        return None;
    }

    // Fewer than k failures make a passing draw certain. Handle that boundary
    // before either falling factorial crosses zero.
    if c > n - k {
        return Some(1.0);
    }

    // Evaluate the ratio of falling factorials instead of forming binomial
    // coefficients that can overflow. These equivalent forms let us use the
    // fewer of c or k factors, each of which is between zero and one.
    let mut all_fail = 1.0f64;
    if c <= k {
        for i in 0..c {
            all_fail *= (n - k - i) as f64 / (n - i) as f64;
        }
    } else {
        for i in 0..k {
            all_fail *= (n - c - i) as f64 / (n - i) as f64;
        }
    }
    Some(1.0 - all_fail)
}

/// Aggregates one profile's rows into its report.
#[must_use]
pub fn aggregate_profile(input: ProfileInput) -> ProfileReport {
    let mut eligible = 0usize;
    let mut ineligible_tasks = Vec::new();
    let mut passed = 0usize;
    let mut excluded_tasks = Vec::new();
    let mut unscored_tasks = Vec::new();
    let mut infrastructure_failed = 0usize;
    let mut harness_faults = 0usize;
    let mut infrastructure_failed_tasks = Vec::new();
    let mut harness_fault_tasks = Vec::new();
    let mut pass_fractions = Vec::new();
    let mut pass_at_k_values = Vec::new();
    let mut pass_pow_k_values = Vec::new();
    let mut by_repo: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut stop_histogram: BTreeMap<String, u64> = BTreeMap::new();
    let mut turns_histogram: BTreeMap<u32, u64> = BTreeMap::new();
    let mut format_errors = 0u64;
    let mut model_calls = 0u64;
    let mut limit_stops = 0u64;
    let mut by_limit: BTreeMap<String, u64> = BTreeMap::new();
    let mut recorded_repetitions = 0u64;
    let k = input.configured_repetitions.max(1);

    for row in &input.tasks {
        // The rates and histograms are operational measurements of what the
        // model and agent actually did, so every recorded repetition feeds
        // them, whatever its task's eligibility verdict: an ineligible task
        // still made model calls and still hit limits, and excluding it would
        // omit those observations from the operational population. Exclusion
        // removes numerator and denominator alike, so it changes the
        // population and can move a rate in either direction — it does not
        // necessarily lower it. Eligibility bounds the scored/pass
        // denominators only — `pass@1`, `pass@k` and `pass^k` below stay over
        // eligible tasks. The console display's repetition counts agree about
        // *eligibility* — neither side drops an ineligible task's repetitions —
        // but not about the exact population: the console increments its
        // repetition total before checking `not_run`, so a never-run
        // placeholder counts there and not here.
        for rep in &row.repetitions {
            // A never-run repetition is not a recorded repetition.
            if rep.reason.as_deref() == Some("not_run") {
                continue;
            }
            recorded_repetitions += 1;
            if let Some(stop) = &rep.stop {
                *stop_histogram.entry(stop.clone()).or_insert(0) += 1;
                if stop == "submitted"
                    && let Some(calls) = rep.model_calls
                {
                    *turns_histogram.entry(calls).or_insert(0) += 1;
                }
            }
            if let Some(limit) = &rep.limit {
                limit_stops += 1;
                *by_limit.entry(limit.clone()).or_insert(0) += 1;
            }
            format_errors += u64::from(rep.format_errors.unwrap_or(0));
            model_calls += u64::from(rep.model_calls.unwrap_or(0));
        }
        if row.eligible == Some(false) {
            ineligible_tasks.push(TaskReason {
                task: row.task.clone(),
                reason: row
                    .ineligible_reason
                    .clone()
                    .unwrap_or_else(|| "ineligible".to_owned()),
            });
            continue;
        }
        eligible += 1;
        if let Some(pass) = task_pass(row) {
            let fraction = pass.passed as f64 / pass.scored as f64;
            if fraction >= 0.5 {
                passed += 1;
            }
            pass_fractions.push(fraction);
            by_repo.entry(row.repo.clone()).or_default().push(fraction);
            if let Some(value) = unbiased_pass_at_k(pass.scored, pass.passed, k) {
                pass_at_k_values.push(value);
            }
            if pass.scored >= k as usize {
                pass_pow_k_values.push(fraction.powi(k as i32));
            }
        }
        // Count each eligible task exactly once, by the pinned task-level
        // rule.
        match task_level(row) {
            TaskLevel::Scored => {}
            TaskLevel::HarnessFault(code) => {
                harness_faults += 1;
                harness_fault_tasks.push(TaskReason {
                    task: row.task.clone(),
                    reason: code,
                });
            }
            TaskLevel::InfrastructureFailed(reason) => {
                infrastructure_failed += 1;
                infrastructure_failed_tasks.push(TaskReason {
                    task: row.task.clone(),
                    reason,
                });
            }
            TaskLevel::Excluded(reason) => excluded_tasks.push(TaskReason {
                task: row.task.clone(),
                reason,
            }),
            TaskLevel::Unscored(reason) => unscored_tasks.push(TaskReason {
                task: row.task.clone(),
                reason,
            }),
            TaskLevel::Empty => {
                infrastructure_failed += 1;
                infrastructure_failed_tasks.push(TaskReason {
                    task: row.task.clone(),
                    reason: "not_run".to_owned(),
                });
            }
        }
    }

    let moments = aiperf_core::model::report::statistics::finite_sample_moments(
        pass_fractions.iter().copied(),
    );
    let (estimate, standard_error) = moments.as_ref().map_or((None, None), |moments| {
        (
            Some(moments.mean),
            moments
                .sample_std
                .map(|sample_std| sample_std / (moments.n as f64).sqrt()),
        )
    });
    let pass_at_k = mean_or_none(&pass_at_k_values);
    let pass_pow_k = mean_or_none(&pass_pow_k_values);
    let breakdown = |groups: BTreeMap<String, Vec<f64>>| {
        groups
            .into_iter()
            .map(|(name, fractions)| {
                let tasks = fractions.len();
                let passed = fractions.iter().filter(|f| **f >= 0.5).count();
                let pass_at_1 = fractions.iter().sum::<f64>() / tasks as f64;
                (
                    name,
                    BreakdownRow {
                        tasks,
                        passed,
                        pass_at_1,
                    },
                )
            })
            .collect()
    };
    // Completeness is an explicit three-state: a fault is an affirmative
    // incomplete close; otherwise the run's own lifecycle record decides, and
    // its absence is `Unknown`, never a silent `Complete`.
    let completion = if infrastructure_failed > 0 || harness_faults > 0 {
        RunCompletion::Incomplete
    } else {
        match input.journal_complete {
            Some(true) => RunCompletion::Complete,
            Some(false) => RunCompletion::Incomplete,
            None => RunCompletion::Unknown,
        }
    };
    let complete = completion == RunCompletion::Complete;
    ProfileReport {
        eligible,
        eligibility_source: input.eligibility_source.clone(),
        passed,
        excluded: excluded_tasks.len(),
        unscored: unscored_tasks.len(),
        infrastructure_failed,
        harness_faults,
        complete,
        completion,
        pass_at_1: PassEstimate {
            estimate,
            standard_error,
            tasks: pass_fractions.len(),
        },
        pass_at_k: PassAtK {
            k,
            estimate: pass_at_k,
            tasks: pass_at_k_values.len(),
        },
        pass_pow_k: PassAtK {
            k,
            estimate: pass_pow_k,
            tasks: pass_pow_k_values.len(),
        },
        excluded_tasks,
        unscored_tasks,
        infrastructure_failed_tasks,
        harness_fault_tasks,
        ineligible_tasks,
        by_repo: breakdown(by_repo),
        stop_reason_histogram: stop_histogram,
        turns_to_submit_histogram: turns_histogram,
        format_error_rate: RateRow {
            numerator: format_errors,
            denominator: model_calls,
            rate: if model_calls == 0 {
                None
            } else {
                Some(format_errors as f64 / model_calls as f64)
            },
        },
        limit_hit_rate: LimitRateRow {
            numerator: limit_stops,
            denominator: recorded_repetitions,
            rate: if recorded_repetitions == 0 {
                None
            } else {
                Some(limit_stops as f64 / recorded_repetitions as f64)
            },
            by_limit,
        },
        tasks: input.tasks,
    }
}

/// Builds the whole report document.
#[must_use]
pub fn build_report(
    aiperf: &str,
    profiles: BTreeMap<String, ProfileInput>,
    fidelity: &FidelityPosture,
) -> RunReport {
    RunReport {
        schema: REPORT_SCHEMA.to_owned(),
        aiperf: aiperf.to_owned(),
        caveats: CAVEATS
            .iter()
            .map(|caveat| (*caveat).to_owned())
            .chain(std::iter::once(fidelity_caveat(fidelity)))
            .collect(),
        profiles: profiles
            .into_iter()
            .map(|(profile, input)| (profile, aggregate_profile(input)))
            .collect(),
    }
}

/// The mean of a nonempty list, else `None`: an estimator over zero
/// observations has no value, and `0.0` would read as a measured zero.
fn mean_or_none(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

/// Formats an optional rate for the Markdown form: `absent` when the rate
/// does not exist (its denominator was zero), else [`fmt4`].
fn fmt4_opt(value: Option<f64>) -> String {
    value.map_or_else(|| "absent".to_owned(), fmt4)
}

/// Formats the pass@1 point estimate and its over-tasks standard error. An
/// estimator over zero contributing tasks has no value at all, so it renders
/// `no scored coverage` rather than `0.0000` (which reads as a measured
/// zero); an undefined standard error (fewer than two contributing tasks)
/// renders `n/a` rather than a zero-width interval.
fn fmt_pass_at_1(estimate: Option<f64>, standard_error: Option<f64>) -> String {
    match estimate {
        None => "no scored coverage".to_owned(),
        Some(estimate) => format!(
            "{} ± {}",
            fmt4(estimate),
            standard_error.map_or_else(|| "n/a".to_owned(), fmt4)
        ),
    }
}

/// Formats a pass@k / pass^k estimate: `no scored coverage` when no task
/// contributes, else [`fmt4`].
fn fmt_pass_at_k(estimate: Option<f64>) -> String {
    estimate.map_or_else(|| "no scored coverage".to_owned(), fmt4)
}

/// Formats one rate/fraction for the Markdown form (four decimals, pinned).
fn fmt4(value: f64) -> String {
    format!("{value:.4}")
}

/// One Markdown table cell for a display label, rendered literally. Harbor
/// task names are not restricted to an identifier alphabet — `validate_task_name`
/// admits `|`, backticks, `*`, `_` and link-shaped text — and a display label
/// must show the task's actual identity. Every character Markdown gives inline
/// meaning to is backslash-escaped: an unescaped `|` ends the cell and shifts
/// every later column, `*org*` would render as emphasis, `` `org` `` as code,
/// `[org](url)` as a link, `<org>` as HTML and `&amp;` as an entity.
///
/// `_` is escaped unconditionally. Intraword underscores (`org__repo`) are not
/// emphasis, but a leading or trailing run (`_org_`) is, and the label alphabet
/// is unrestricted, so a flanking analysis would only reintroduce the defect
/// for the cases it misjudges.
///
/// Shared by eval report projections. CR and LF render as the visible `\r` and
/// `\n` escape sequences instead of introducing another physical table row; a
/// value that already contains the literal two-character text `\r` or `\n`
/// therefore renders the same as one containing the control character (the
/// structured JSON document keeps the exact value).
pub fn md_cell(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '\r' => out.push_str("\\r"),
            '\n' => out.push_str("\\n"),
            character => {
                if matches!(
                    character,
                    '\\' | '`' | '*' | '_' | '~' | '[' | ']' | '<' | '>' | '|' | '&'
                ) {
                    out.push('\\');
                }
                out.push(character);
            }
        }
    }
    out
}

/// One Markdown inline code span for a display label. The fence is one
/// backtick longer than the longest backtick run in the text, so a name that
/// itself carries backticks still renders as code instead of closing the span
/// early.
fn md_code(text: &str) -> String {
    let longest_run = text
        .split(|character| character != '`')
        .map(str::len)
        .max()
        .unwrap_or(0);
    let fence = "`".repeat(longest_run + 1);
    // CommonMark strips one leading and trailing space from a span that both
    // begins and ends with a backtick.
    let pad = if text.starts_with('`') || text.ends_with('`') {
        " "
    } else {
        ""
    };
    format!("{fence}{pad}{text}{pad}{fence}")
}

/// Renders the report's Markdown form (`report.md`). Byte-deterministic for
/// a fixed document.
#[must_use]
pub fn render_markdown(report: &RunReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# Eval report");
    let _ = writeln!(out);
    let _ = writeln!(out, "- schema: `{}`", report.schema);
    let _ = writeln!(out, "- aiperf: `{}`", report.aiperf);
    let _ = writeln!(out);
    let _ = writeln!(out, "## Caveats");
    let _ = writeln!(out);
    for caveat in &report.caveats {
        let _ = writeln!(out, "- {caveat}");
    }
    for (profile, aggregate) in &report.profiles {
        let _ = writeln!(out);
        let _ = writeln!(out, "## Endpoint profile {}", md_code(profile));
        let _ = writeln!(out);
        // Unknown is printed distinctly from an affirmative incomplete close:
        // both are `complete: false`, but only one is established.
        let completion = aggregate.completion.label();
        let _ = writeln!(
            out,
            "**{} passed / {} eligible, {} excluded, {} unscored, {} infrastructure-failed, {} harness-faulted** — {completion}",
            aggregate.passed,
            aggregate.eligible,
            aggregate.excluded,
            aggregate.unscored,
            aggregate.infrastructure_failed,
            aggregate.harness_faults,
        );
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "- eligibility source: `{}`",
            aggregate.eligibility_source
        );
        let _ = writeln!(
            out,
            "- pass@1: {} ({} {})",
            fmt_pass_at_1(
                aggregate.pass_at_1.estimate,
                aggregate.pass_at_1.standard_error
            ),
            aggregate.pass_at_1.tasks,
            task_noun(aggregate.pass_at_1.tasks)
        );
        let _ = writeln!(
            out,
            "- pass@{}: {} ({} {}); pass^{}: {}",
            aggregate.pass_at_k.k,
            fmt_pass_at_k(aggregate.pass_at_k.estimate),
            aggregate.pass_at_k.tasks,
            task_noun(aggregate.pass_at_k.tasks),
            aggregate.pass_pow_k.k,
            fmt_pass_at_k(aggregate.pass_pow_k.estimate)
        );
        let _ = writeln!(
            out,
            "- format errors: {}/{} model calls ({})",
            aggregate.format_error_rate.numerator,
            aggregate.format_error_rate.denominator,
            fmt4_opt(aggregate.format_error_rate.rate)
        );
        let _ = writeln!(
            out,
            "- limit stops: {}/{} repetitions ({})",
            aggregate.limit_hit_rate.numerator,
            aggregate.limit_hit_rate.denominator,
            fmt4_opt(aggregate.limit_hit_rate.rate)
        );
        // The per-kind breakdown is a report field (`limit_hit_rate.by_limit`):
        // a Markdown reader must be able to tell which limit stopped the
        // repetitions, exactly as the JSON carries it.
        if !aggregate.limit_hit_rate.by_limit.is_empty() {
            let _ = writeln!(
                out,
                "- limit stops by kind: {}",
                aggregate
                    .limit_hit_rate
                    .by_limit
                    .iter()
                    .map(|(limit, count)| format!("`{limit}` {count}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        if !aggregate.by_repo.is_empty() {
            let _ = writeln!(out);
            let _ = writeln!(out, "| repository | tasks | passed | pass@1 |");
            let _ = writeln!(out, "| --- | ---: | ---: | ---: |");
            for (repo, row) in &aggregate.by_repo {
                let _ = writeln!(
                    out,
                    "| {} | {} | {} | {} |",
                    md_cell(repo),
                    row.tasks,
                    row.passed,
                    fmt4(row.pass_at_1)
                );
            }
        }
        if !aggregate.stop_reason_histogram.is_empty() {
            let _ = writeln!(out);
            let _ = writeln!(out, "Stop reasons:");
            for (stop, count) in &aggregate.stop_reason_histogram {
                let _ = writeln!(out, "- {stop}: {count}");
            }
        }
        if !aggregate.turns_to_submit_histogram.is_empty() {
            let _ = writeln!(out);
            let _ = writeln!(out, "Turns to submit (model calls):");
            for (turns, count) in &aggregate.turns_to_submit_histogram {
                let _ = writeln!(out, "- {turns}: {count}");
            }
        }
        if !aggregate.excluded_tasks.is_empty() {
            let _ = writeln!(out);
            let _ = writeln!(out, "Excluded tasks:");
            for task in &aggregate.excluded_tasks {
                let _ = writeln!(out, "- {}: {}", md_code(&task.task), task.reason);
            }
        }
        if !aggregate.unscored_tasks.is_empty() {
            let _ = writeln!(out);
            let _ = writeln!(out, "Unscored tasks:");
            for task in &aggregate.unscored_tasks {
                let _ = writeln!(out, "- {}: {}", md_code(&task.task), task.reason);
            }
        }
        if !aggregate.infrastructure_failed_tasks.is_empty() {
            let _ = writeln!(out);
            let _ = writeln!(out, "Infrastructure-failed tasks:");
            for task in &aggregate.infrastructure_failed_tasks {
                let _ = writeln!(out, "- {}: {}", md_code(&task.task), task.reason);
            }
        }
        if !aggregate.harness_fault_tasks.is_empty() {
            let _ = writeln!(out);
            let _ = writeln!(out, "Harness-faulted tasks:");
            for task in &aggregate.harness_fault_tasks {
                let _ = writeln!(out, "- {}: {}", md_code(&task.task), task.reason);
            }
        }
        if !aggregate.ineligible_tasks.is_empty() {
            let _ = writeln!(out);
            let _ = writeln!(out, "Ineligible tasks:");
            for task in &aggregate.ineligible_tasks {
                let _ = writeln!(out, "- {}: {}", md_code(&task.task), task.reason);
            }
        }
    }
    out
}

/// Classifies a task-level worst classification for the counts: used by the
/// reader to keep one line per task.
pub fn classification_kind(classification: &TrialClassification) -> &'static str {
    match classification {
        TrialClassification::Scored { .. } => "scored",
        TrialClassification::Excluded { .. } => "excluded",
        TrialClassification::Unscored { .. } => "unscored",
        TrialClassification::InfrastructureFailed { .. } => "infrastructure_failed",
        TrialClassification::HarnessFault { .. } => "harness_fault",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(task: &str, passes: &[bool]) -> ReportTaskRow {
        ReportTaskRow {
            task: task.to_owned(),
            repo: "org__repo".to_owned(),
            eligible: None,
            ineligible_reason: None,
            repetitions: passes
                .iter()
                .map(|passed| RepetitionRow {
                    classification: "scored".to_owned(),
                    reason: None,
                    passed: Some(*passed),
                    reward: Some(if *passed { 1.0 } else { 0.0 }),
                    stop: Some("submitted".to_owned()),
                    limit: None,
                    model_calls: Some(7),
                    format_errors: Some(0),
                })
                .collect(),
        }
    }

    #[test]
    fn unbiased_pass_at_k_matches_the_closed_form() {
        // n=4, c=3, k=2: 1 - C(1,2)/C(4,2) = 1 - 0 = 1.
        assert_eq!(unbiased_pass_at_k(4, 3, 2), Some(1.0));
        // n=4, c=1, k=2: 1 - C(3,2)/C(4,2) = 1 - 3/6 = 0.5.
        assert_eq!(unbiased_pass_at_k(4, 1, 2), Some(0.5));
        // n=1, k=2: not estimable.
        assert_eq!(unbiased_pass_at_k(1, 1, 2), None);
        // k=1: pass@1 per task.
        assert_eq!(unbiased_pass_at_k(4, 3, 1), Some(0.75));
    }

    #[test]
    fn unbiased_pass_at_k_handles_boundaries() {
        assert_eq!(unbiased_pass_at_k(0, 0, 0), None);
        assert_eq!(unbiased_pass_at_k(0, 0, 1), None);
        assert_eq!(unbiased_pass_at_k(10, 0, 2), Some(0.0));
        assert_eq!(unbiased_pass_at_k(10, 10, 2), Some(1.0));
        // Fewer than k failures make at least one pass certain.
        assert_eq!(unbiased_pass_at_k(10, 9, 2), Some(1.0));
        assert_eq!(unbiased_pass_at_k(2, 0, 2), Some(0.0));
    }

    #[test]
    fn unbiased_pass_at_k_avoids_binomial_overflow() {
        // Both unscaled coefficients overflow for these inputs. With c=1 the
        // exact ratio simplifies to (n-k)/n.
        assert_eq!(unbiased_pass_at_k(1_100, 1, 550), Some(0.5));
        assert_eq!(unbiased_pass_at_k(10_000, 1, 2_500), Some(0.25));
        // Fewer than k failures make the failure coefficient exactly zero.
        assert_eq!(unbiased_pass_at_k(10_000, 9_999, 5_000), Some(1.0));
    }

    /// Pins the estimator's non-degenerate `n > k` branch as reachable through
    /// `aggregate_profile` and serialization, then the report-reachable
    /// `n == k` and `n < k` shapes. `n > k` is not an ordinary report value:
    /// the reader refuses any repetition index at or beyond the plan's
    /// configured repetitions, so every report it produces has `n <= k`. The
    /// falling-factorial formulation agrees with the naive order to within
    /// one ULP, far inside the `1e-9` tolerance, so this pins the mathematical
    /// result rather than one evaluation order's rounding.
    #[test]
    fn unbiased_pass_at_k_pins_ordinary_values_through_the_report() {
        // (scored, passed, k, expected). The first two take the c <= k branch;
        // the next two take c > k, including c = n - k, the smallest c at which
        // a non-strict guard would short-circuit to a certain pass — which is
        // what makes it catch a `>` -> `>=` mutation. The last two are
        // report-reachable `n == k` shapes.
        let cases = [
            // n=6, c=2, k=2: 1 - C(4,2)/C(6,2) = 1 - 6/15 = 0.6.
            (6, 2, 2, 0.6),
            // n=8, c=2, k=3: 1 - C(6,3)/C(8,3) = 1 - 20/56 = 9/14.
            (8, 2, 3, 9.0 / 14.0),
            // n=10, c=3, k=2: 1 - C(7,2)/C(10,2) = 1 - 21/45 = 8/15.
            (10, 3, 2, 8.0 / 15.0),
            // n=6, c=4, k=2: 1 - C(2,2)/C(6,2) = 1 - 1/15 = 14/15.
            (6, 4, 2, 14.0 / 15.0),
            // n=2, c=1, k=2: c > n - k, so at least one pass is certain.
            (2, 1, 2, 1.0),
            // n=2, c=0, k=2: 1 - C(2,2)/C(2,2) = 0.
            (2, 0, 2, 0.0),
        ];

        for (scored, passed, k, expected) in cases {
            let estimate = unbiased_pass_at_k(scored, passed, k).expect("estimable");
            assert!(
                (estimate - expected).abs() < 1e-9,
                "{scored}/{passed}/{k}: {estimate}"
            );

            let mut repetitions = vec![true; passed];
            repetitions.resize(scored, false);
            let report = aggregate_profile(ProfileInput {
                configured_repetitions: k,
                journal_complete: Some(true),
                eligibility_source: "plan".to_owned(),
                tasks: vec![row(
                    &format!("{scored}-scored-{passed}-passed"),
                    &repetitions,
                )],
            });
            assert_eq!(report.pass_at_k.k, k);
            assert_eq!(report.pass_at_k.tasks, 1);
            let estimate = report.pass_at_k.estimate.expect("estimable");
            assert!(
                (estimate - expected).abs() < 1e-9,
                "{scored}/{passed}/{k}: {estimate}"
            );
            let json = serde_json::to_value(&report).unwrap();
            let estimate = json["pass_at_k"]["estimate"].as_f64().expect("number");
            assert!(
                (estimate - expected).abs() < 1e-9,
                "{scored}/{passed}/{k}: {estimate}"
            );
        }

        // Two tasks prove the aggregate is a real mean rather than one task's
        // pass-through: (1.0 + 0.0) / 2 = 0.5.
        let report = aggregate_profile(ProfileInput {
            configured_repetitions: 2,
            journal_complete: Some(true),
            eligibility_source: "plan".to_owned(),
            tasks: vec![
                row("two-task-pass", &[true, false]),
                row("two-task-fail", &[false, false]),
            ],
        });
        assert_eq!(report.pass_at_k.tasks, 2);
        let estimate = report.pass_at_k.estimate.expect("estimable");
        assert!((estimate - 0.5).abs() < 1e-9, "{estimate}");
        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(json["pass_at_k"]["estimate"].as_f64(), Some(0.5));

        // Fewer scored repetitions than configured repetitions is also
        // report-reachable, and the estimator abstains: null, not zero.
        let report = aggregate_profile(ProfileInput {
            configured_repetitions: 2,
            journal_complete: Some(true),
            eligibility_source: "plan".to_owned(),
            tasks: vec![row("one-scored-of-two", &[true])],
        });
        assert_eq!(report.pass_at_k.tasks, 0);
        assert_eq!(report.pass_at_k.estimate, None);
        let json = serde_json::to_value(&report).unwrap();
        assert!(json["pass_at_k"]["estimate"].is_null());
    }

    #[test]
    fn large_repetition_pass_at_k_is_finite_in_the_serialized_report() {
        let mut passes = vec![false; 1_100];
        passes[0] = true;
        let report = aggregate_profile(ProfileInput {
            configured_repetitions: 550,
            journal_complete: Some(true),
            eligibility_source: "plan".to_owned(),
            tasks: vec![row("large", &passes)],
        });
        assert_eq!(report.pass_at_k.k, 550);
        assert_eq!(report.pass_at_k.tasks, 1);
        assert_eq!(report.pass_at_k.estimate, Some(0.5));

        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(json["pass_at_k"]["estimate"], serde_json::json!(0.5));
    }

    #[test]
    fn single_task_profile_reads_one_task_in_markdown() {
        // A profile whose only scored task is one task must read "(1 task)"
        // in both the pass@1 and pass@k lines, never "(1 tasks)".
        let report = build_report(
            "test",
            BTreeMap::from([(
                "p".to_owned(),
                ProfileInput {
                    configured_repetitions: 1,
                    journal_complete: Some(true),
                    eligibility_source: "plan".to_owned(),
                    tasks: vec![row("only", &[true])],
                },
            )]),
            &FidelityPosture::default(),
        );
        let markdown = render_markdown(&report);
        assert!(markdown.contains("(1 task)"), "{markdown}");
        assert!(!markdown.contains("1 tasks"), "{markdown}");
    }

    #[test]
    fn aggregate_counts_and_estimates() {
        let input = ProfileInput {
            configured_repetitions: 2,
            journal_complete: Some(true),
            eligibility_source: "plan".to_owned(),
            tasks: vec![
                row("a", &[true, true]),
                row("b", &[true, false]),
                row("c", &[false, false]),
                ReportTaskRow {
                    repetitions: vec![RepetitionRow {
                        classification: "unscored".to_owned(),
                        reason: Some("verifier_not_applicable".to_owned()),
                        passed: None,
                        reward: None,
                        stop: Some("submitted".to_owned()),
                        limit: None,
                        model_calls: Some(3),
                        format_errors: Some(1),
                    }],
                    ..row("d", &[])
                },
                ReportTaskRow {
                    repetitions: vec![RepetitionRow {
                        classification: "excluded".to_owned(),
                        reason: Some("cancelled".to_owned()),
                        passed: None,
                        reward: None,
                        stop: Some("cancelled".to_owned()),
                        limit: None,
                        model_calls: None,
                        format_errors: None,
                    }],
                    ..row("e", &[])
                },
            ],
        };
        let report = aggregate_profile(input);
        assert_eq!(report.eligible, 5);
        assert_eq!(report.passed, 2); // a (1.0) and b (0.5)
        assert_eq!(report.unscored, 1);
        assert_eq!(report.excluded, 1);
        assert_eq!(report.infrastructure_failed, 0);
        assert!(report.complete);
        // pass@1 over a=1.0, b=0.5, c=0.0: mean 0.5, sample std sqrt(1/3*...
        assert_eq!(report.pass_at_1.estimate, Some(0.5));
        assert_eq!(report.pass_at_1.tasks, 3);
        // pass@2: a: 1-C(0,2)/C(2,2)=1; b: 1-C(1,2)/C(2,2)=1-0=1? C(1,2)=0 →
        // 1; c: 1-C(2,2)/C(2,2)=0. Mean = 2/3.
        assert_eq!(report.pass_at_k.estimate, Some(2.0 / 3.0));
        // pass^2: 1, 0.25, 0 → 0.4166666666666667.
        assert_eq!(report.pass_pow_k.estimate, Some(5.0 / 12.0));
        // Stops: a,b,c submit twice each at 7 calls, d once at 3 calls; e's
        // stop is "cancelled".
        assert_eq!(report.stop_reason_histogram.get("submitted"), Some(&7));
        assert_eq!(report.stop_reason_histogram.get("cancelled"), Some(&1));
        assert_eq!(report.turns_to_submit_histogram.get(&7), Some(&6));
        assert_eq!(report.turns_to_submit_histogram.get(&3), Some(&1));
        assert_eq!(report.format_error_rate.numerator, 1);
        assert_eq!(report.format_error_rate.denominator, 3 + 7 * 6);
    }

    /// One repetition row the way the reader writes it: the classification's
    /// `kind` label plus the reason's wire spelling (`reporting.rs`'s
    /// `classification_reason` — the cause/code/reason label, never the kind).
    fn rep(classification: &TrialClassification, reason: Option<&str>) -> RepetitionRow {
        RepetitionRow {
            classification: classification_kind(classification).to_owned(),
            reason: reason.map(ToOwned::to_owned),
            passed: None,
            reward: None,
            stop: None,
            limit: None,
            model_calls: None,
            format_errors: None,
        }
    }

    /// An admission refusal is EXCLUDED, not infrastructure loss: it stays out
    /// of the retry/incomplete accounting, so the run stays complete.
    ///
    /// This is the report-layer half of the admission-refusal contract. The
    /// trial-layer half is
    /// `pre_effect_provision_refusals_are_admission_refusals_not_retryable_infrastructure`
    /// (`aiperf_eval::runs`); this pins the consequence — that a permanently
    /// refused trial does not mark the run incomplete. The control below is the
    /// infrastructure-failure classification of the same refusal
    /// (`environment_open` as an infrastructure failure), which does.
    #[test]
    fn admission_refusal_is_excluded_and_keeps_the_run_complete() {
        use crate::model::report::classification::{
            ExclusionReason, NotRunReason, VerificationOutcome, classify_trial,
        };

        let refused = classify_trial(
            None,
            &VerificationOutcome::NotRun {
                reason: NotRunReason::AdmissionRefused,
            },
        );
        assert_eq!(
            refused,
            TrialClassification::Excluded {
                reason: ExclusionReason::AdmissionRefused,
            }
        );
        let report = aggregate_profile(ProfileInput {
            configured_repetitions: 1,
            journal_complete: Some(true),
            eligibility_source: "plan".to_owned(),
            tasks: vec![ReportTaskRow {
                repetitions: vec![rep(&refused, Some("admission_refused"))],
                ..row("refused", &[])
            }],
        });
        assert_eq!(report.excluded, 1);
        assert_eq!(report.infrastructure_failed, 0);
        assert_eq!(report.harness_faults, 0);
        assert!(
            report.complete,
            "a permanent admission refusal is not infrastructure loss"
        );
        assert_eq!(report.excluded_tasks.len(), 1);
        assert_eq!(report.excluded_tasks[0].reason, "admission_refused");

        // The control: classified as an infrastructure failure, the same refusal is
        // an infrastructure failure, and it does mark the run incomplete.
        let environment_open = classify_trial(
            None,
            &VerificationOutcome::NotRun {
                reason: NotRunReason::EnvironmentOpen,
            },
        );
        let report = aggregate_profile(ProfileInput {
            configured_repetitions: 1,
            journal_complete: Some(true),
            eligibility_source: "plan".to_owned(),
            tasks: vec![ReportTaskRow {
                repetitions: vec![rep(&environment_open, None)],
                ..row("lost", &[])
            }],
        });
        assert_eq!(report.infrastructure_failed, 1);
        assert!(
            !report.complete,
            "infrastructure loss must mark the run incomplete"
        );
    }

    /// The pinned task-level rule: a task with at least one scored repetition
    /// is scored; otherwise it takes the most severe of its repetitions
    /// (harness fault > infrastructure failure > excluded > unscored) and keeps
    /// the first-seen reason at that level.
    ///
    /// The rule decides every count in the report and the headline
    /// `complete` flag, and no test asserted the ordering before this one.
    #[test]
    fn task_level_takes_the_most_severe_repetition_and_its_first_reason() {
        use aiperf_core::model::agent::stop::{HarnessFaultCode, InfrastructureCause};

        use crate::model::report::classification::{ExclusionReason, UnscoredReason};

        let unscored = rep(
            &TrialClassification::Unscored {
                reason: UnscoredReason::VerifierNotApplicable,
            },
            Some("verifier_not_applicable"),
        );
        let unscored_other = rep(
            &TrialClassification::Unscored {
                reason: UnscoredReason::NoVerifierInput,
            },
            Some("no_verifier_input"),
        );
        let excluded = rep(
            &TrialClassification::Excluded {
                reason: ExclusionReason::Cancelled,
            },
            Some("cancelled"),
        );
        let excluded_other = rep(
            &TrialClassification::Excluded {
                reason: ExclusionReason::InvalidVerifier,
            },
            Some("invalid_verifier"),
        );
        let infrastructure = rep(
            &TrialClassification::InfrastructureFailed {
                cause: InfrastructureCause::ContainerLost,
                trials: 1,
            },
            Some("container_lost"),
        );
        let infrastructure_other = rep(
            &TrialClassification::InfrastructureFailed {
                cause: InfrastructureCause::TrajectoryStorage,
                trials: 1,
            },
            Some("trajectory_storage"),
        );
        let harness = rep(
            &TrialClassification::HarnessFault {
                code: HarnessFaultCode::SettlementLost,
            },
            Some("settlement_lost"),
        );
        let harness_other = rep(
            &TrialClassification::HarnessFault {
                code: HarnessFaultCode::RetireAccounting,
            },
            Some("retire_accounting"),
        );
        let scored = row("t", &[true])
            .repetitions
            .into_iter()
            .next()
            .expect("one scored repetition");

        // (label, repetitions, the bucket the task must land in, its reason)
        let cases: Vec<(&str, Vec<RepetitionRow>, &str, Option<&str>)> = vec![
            (
                "unscored then excluded",
                vec![unscored.clone(), excluded.clone()],
                "excluded",
                Some("cancelled"),
            ),
            (
                "excluded then infrastructure",
                vec![excluded.clone(), infrastructure.clone()],
                "infrastructure_failed",
                Some("container_lost"),
            ),
            (
                "infrastructure then harness",
                vec![infrastructure.clone(), harness.clone()],
                "harness_fault",
                Some("settlement_lost"),
            ),
            (
                "harness then infrastructure",
                vec![harness.clone(), infrastructure.clone()],
                "harness_fault",
                Some("settlement_lost"),
            ),
            (
                "two exclusions keep the first reason",
                vec![excluded.clone(), excluded_other],
                "excluded",
                Some("cancelled"),
            ),
            (
                "two infrastructure failures keep the first reason",
                vec![infrastructure.clone(), infrastructure_other],
                "infrastructure_failed",
                Some("container_lost"),
            ),
            (
                "two harness faults keep the first reason",
                vec![harness.clone(), harness_other],
                "harness_fault",
                Some("settlement_lost"),
            ),
            (
                "two unscored repetitions keep the first reason",
                vec![unscored.clone(), unscored_other],
                "unscored",
                Some("verifier_not_applicable"),
            ),
            (
                "a score anywhere wins outright",
                vec![harness, scored],
                "scored",
                None,
            ),
        ];
        for (label, repetitions, bucket, reason) in cases {
            let report = aggregate_profile(ProfileInput {
                configured_repetitions: 1,
                journal_complete: Some(true),
                eligibility_source: "plan".to_owned(),
                tasks: vec![ReportTaskRow {
                    repetitions,
                    ..row("t", &[])
                }],
            });
            let (count, recorded) = match bucket {
                "excluded" => (report.excluded, report.excluded_tasks.first()),
                "infrastructure_failed" => (
                    report.infrastructure_failed,
                    report.infrastructure_failed_tasks.first(),
                ),
                "harness_fault" => (report.harness_faults, report.harness_fault_tasks.first()),
                "unscored" => (report.unscored, report.unscored_tasks.first()),
                "scored" => (report.passed, None),
                other => panic!("unknown bucket {other}"),
            };
            assert_eq!(count, 1, "{label}: the task must land in {bucket}");
            assert_eq!(
                recorded.map(|task| task.reason.as_str()),
                reason,
                "{label}: the recorded reason"
            );
            // Only infrastructure loss and a harness fault make the run
            // incomplete; the other buckets leave it complete.
            assert_eq!(
                report.complete,
                !matches!(bucket, "infrastructure_failed" | "harness_fault"),
                "{label}: completeness"
            );
        }
    }

    #[test]
    fn ineligible_tasks_are_counted_out() {
        let mut ineligible = row("z", &[true]);
        ineligible.eligible = Some(false);
        ineligible.ineligible_reason = Some("oracle_failed".to_owned());
        let input = ProfileInput {
            configured_repetitions: 1,
            journal_complete: None,
            eligibility_source: "eligibility.json".to_owned(),
            tasks: vec![row("a", &[true]), ineligible],
        };
        let report = aggregate_profile(input);
        assert_eq!(report.eligible, 1);
        assert_eq!(report.ineligible_tasks.len(), 1);
        assert_eq!(report.ineligible_tasks[0].reason, "oracle_failed");
        assert_eq!(report.eligibility_source, "eligibility.json");
        assert_eq!(report.pass_at_1.estimate, Some(1.0));
        // One contributing task has no sample standard deviation: the
        // over-tasks standard error is absent, never a zero-width interval.
        assert_eq!(report.pass_at_1.standard_error, None);
    }

    /// An ineligible task's recorded repetitions still feed the operational
    /// rates and histograms: an ineligible task made model calls and hit
    /// limits, so excluding its repetitions would omit those observations
    /// from the operational population. Eligibility bounds the scored/pass
    /// denominators only, so the pass estimators keep excluding it.
    ///
    /// This is the population decision:
    /// the rates and histograms cover every recorded repetition, eligible or
    /// not. Reverting to the eligible-only accumulation makes every
    /// assertion below read the smaller eligible-only numbers and fail.
    #[test]
    fn ineligible_repetitions_feed_the_rates_and_histograms() {
        let mut ineligible = ReportTaskRow {
            repetitions: vec![RepetitionRow {
                classification: "scored".to_owned(),
                reason: None,
                passed: Some(false),
                reward: Some(0.0),
                stop: Some("submitted".to_owned()),
                limit: Some("model_calls".to_owned()),
                model_calls: Some(3),
                format_errors: Some(2),
            }],
            ..row("z", &[])
        };
        ineligible.eligible = Some(false);
        ineligible.ineligible_reason = Some("known_issue".to_owned());
        let input = ProfileInput {
            configured_repetitions: 1,
            journal_complete: Some(true),
            eligibility_source: "eligibility.json".to_owned(),
            // Eligible "a": 1 repetition, 7 model calls, 1 format error, no
            // limit. Ineligible "z": 1 repetition, 3 model calls, 2 format
            // errors, one limit stop.
            tasks: vec![
                ReportTaskRow {
                    repetitions: vec![RepetitionRow {
                        classification: "scored".to_owned(),
                        reason: None,
                        passed: Some(true),
                        reward: Some(1.0),
                        stop: Some("submitted".to_owned()),
                        limit: None,
                        model_calls: Some(7),
                        format_errors: Some(1),
                    }],
                    ..row("a", &[])
                },
                ineligible,
            ],
        };
        let report = aggregate_profile(input);
        // Eligibility still bounds the scored/pass denominators.
        assert_eq!(report.eligible, 1);
        assert_eq!(report.pass_at_1.estimate, Some(1.0));
        assert_eq!(report.pass_at_1.tasks, 1);
        // The rates and histograms cover both recorded repetitions.
        assert_eq!(report.format_error_rate.numerator, 1 + 2);
        assert_eq!(report.format_error_rate.denominator, 7 + 3);
        assert_eq!(report.limit_hit_rate.numerator, 1);
        assert_eq!(report.limit_hit_rate.denominator, 2);
        assert_eq!(report.limit_hit_rate.by_limit.get("model_calls"), Some(&1));
        assert_eq!(report.stop_reason_histogram.get("submitted"), Some(&2));
        assert_eq!(report.turns_to_submit_histogram.get(&7), Some(&1));
        assert_eq!(report.turns_to_submit_histogram.get(&3), Some(&1));
    }

    /// A run whose every eligible task is excluded (or never ran) has no
    /// scored coverage. The estimators are absent — never `0.0`, which reads
    /// as a measured zero — and the Markdown says so (a
    /// zero-valued estimate with zero contributing tasks renders "No scored
    /// coverage", not "0% accuracy").
    #[test]
    fn zero_scored_coverage_has_no_estimate() {
        let excluded = |task: &str| ReportTaskRow {
            repetitions: vec![RepetitionRow {
                classification: "excluded".to_owned(),
                reason: Some("cancelled".to_owned()),
                passed: None,
                reward: None,
                stop: Some("cancelled".to_owned()),
                limit: None,
                model_calls: None,
                format_errors: None,
            }],
            ..row(task, &[])
        };
        let report = aggregate_profile(ProfileInput {
            configured_repetitions: 2,
            journal_complete: Some(true),
            eligibility_source: "plan".to_owned(),
            tasks: vec![excluded("a"), excluded("b")],
        });
        assert_eq!(report.eligible, 2);
        assert_eq!(report.excluded, 2);
        assert_eq!(report.pass_at_1.tasks, 0);
        assert_eq!(report.pass_at_1.estimate, None);
        assert_eq!(report.pass_at_1.standard_error, None);
        assert_eq!(report.pass_at_k.estimate, None);
        assert_eq!(report.pass_pow_k.estimate, None);
        // The JSON carries the absence as null, never a fabricated 0.0.
        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(json["pass_at_1"]["estimate"], serde_json::Value::Null);
        assert_eq!(json["pass_at_1"]["standard_error"], serde_json::Value::Null);
        assert_eq!(json["pass_at_k"]["estimate"], serde_json::Value::Null);
        assert_eq!(json["pass_pow_k"]["estimate"], serde_json::Value::Null);
        // The Markdown names the missing coverage instead of printing a score.
        let markdown = render_markdown(&build_report(
            "test",
            BTreeMap::from([(
                "p".to_owned(),
                ProfileInput {
                    configured_repetitions: 2,
                    journal_complete: Some(true),
                    eligibility_source: "plan".to_owned(),
                    tasks: vec![excluded("a"), excluded("b")],
                },
            )]),
            &FidelityPosture::default(),
        ));
        assert!(
            markdown.contains("- pass@1: no scored coverage (0 tasks)"),
            "{markdown}"
        );
        assert!(
            markdown.contains("- pass@2: no scored coverage (0 tasks); pass^2: no scored coverage"),
            "{markdown}"
        );
        // The estimator lines carry no numeric score. A real rate over a
        // nonzero denominator (here the limit-hit rate 0/2) still prints
        // `0.0000`, so the assertion is scoped to the estimator lines.
        for line in markdown.lines().filter(|line| line.starts_with("- pass@")) {
            assert!(
                !line.contains("0.0000") && !line.contains("±"),
                "estimator line printed a score: {line}"
            );
        }
    }

    #[test]
    fn ineligible_task_repetitions_stay_in_the_repetition_level_aggregates() {
        // An ineligible task still ran its agent. The rates and histograms are
        // documented over "all recorded repetitions", so eligibility bounds the
        // scored/pass denominators only — never the repetition-level
        // aggregates, and never their numerators.
        //
        // The ineligible task carries a *distinct, nonzero* contribution to
        // every numerator: 3 format errors over 5 model calls, and one
        // `model_calls` limit stop. A future change that filtered the
        // ineligible task out of the numerators while leaving the denominators
        // alone would move each rate and be caught here — with zero-valued
        // numerators it would not.
        let mut eligible = row("a", &[true]);
        eligible.repetitions[0].format_errors = Some(0);
        eligible.repetitions[0].model_calls = Some(7);
        let mut ineligible = row("z", &[true]);
        ineligible.eligible = Some(false);
        ineligible.ineligible_reason = Some("oracle_failed".to_owned());
        ineligible.repetitions[0].stop = Some("limit".to_owned());
        ineligible.repetitions[0].limit = Some("model_calls".to_owned());
        ineligible.repetitions[0].model_calls = Some(5);
        ineligible.repetitions[0].format_errors = Some(3);
        let input = ProfileInput {
            configured_repetitions: 1,
            journal_complete: Some(true),
            eligibility_source: "eligibility.json".to_owned(),
            tasks: vec![eligible, ineligible],
        };
        let report = aggregate_profile(input);
        // Eligibility still bounds the scored population.
        assert_eq!(report.eligible, 1);
        assert_eq!(report.pass_at_1.tasks, 1);
        assert_eq!(report.ineligible_tasks.len(), 1);
        // Stop histogram: the eligible task submitted, the ineligible one hit
        // its model-call limit. Both are counted.
        assert_eq!(report.stop_reason_histogram.get("submitted"), Some(&1));
        assert_eq!(report.stop_reason_histogram.get("limit"), Some(&1));
        // Only a submitted repetition contributes turns-to-submit.
        assert_eq!(report.turns_to_submit_histogram.get(&7), Some(&1));
        // The format-error numerator and denominator both span both tasks:
        // 3 / (7 + 5). A numerator-only eligibility filter would leave 0/12.
        assert_eq!(report.format_error_rate.numerator, 3);
        assert_eq!(report.format_error_rate.denominator, 12);
        assert_eq!(report.format_error_rate.rate, Some(0.25));
        // The limit-hit numerator and denominator both span both tasks: 1 / 2.
        // A numerator-only eligibility filter would leave 0/2.
        assert_eq!(report.limit_hit_rate.numerator, 1);
        assert_eq!(report.limit_hit_rate.denominator, 2);
        assert_eq!(report.limit_hit_rate.rate, Some(0.5));
        assert_eq!(report.limit_hit_rate.by_limit.get("model_calls"), Some(&1));
    }

    #[test]
    fn markdown_carries_the_limit_stop_breakdown() {
        // `limit_hit_rate.by_limit` is a report field; the Markdown form must
        // not drop it (a field present in one rendering and absent from
        // another is a fidelity defect).
        let mut limited = row("a", &[true]);
        limited.repetitions[0].stop = Some("limit".to_owned());
        limited.repetitions[0].limit = Some("model_calls".to_owned());
        let mut wall = row("b", &[true]);
        wall.repetitions[0].stop = Some("limit".to_owned());
        wall.repetitions[0].limit = Some("wall_time".to_owned());
        let report = build_report(
            "test",
            BTreeMap::from([(
                "p".to_owned(),
                ProfileInput {
                    configured_repetitions: 1,
                    journal_complete: Some(true),
                    eligibility_source: "plan".to_owned(),
                    tasks: vec![limited, wall],
                },
            )]),
            &FidelityPosture::default(),
        );
        let markdown = render_markdown(&report);
        assert!(
            markdown.contains("- limit stops: 2/2 repetitions (1.0000)"),
            "{markdown}"
        );
        assert!(
            markdown.contains("- limit stops by kind: `model_calls` 1, `wall_time` 1"),
            "{markdown}"
        );
    }

    #[test]
    fn markdown_escapes_task_names_that_carry_markdown_syntax() {
        // Harbor task names are not restricted to an identifier alphabet
        // (`validate_task_name` admits `|`, backticks, `*`, `_` and link-shaped
        // text), so the Markdown form must render every label literally: an
        // unescaped `|` ends a table cell, `*x*` renders as emphasis, a
        // backtick opens a code span and `[x](y)` renders as a link — each
        // would show something other than the task's actual identity.
        let repo_row = |task: &str, repo: &str| {
            let mut row = row(task, &[true]);
            row.repo = repo.to_owned();
            row
        };
        let ticked = ReportTaskRow {
            repetitions: vec![RepetitionRow {
                classification: "excluded".to_owned(),
                reason: Some("cancelled".to_owned()),
                passed: None,
                reward: None,
                stop: Some("cancelled".to_owned()),
                limit: None,
                model_calls: None,
                format_errors: None,
            }],
            ..row("we`ird", &[])
        };
        let report = build_report(
            "test",
            BTreeMap::from([(
                "p".to_owned(),
                ProfileInput {
                    configured_repetitions: 1,
                    journal_complete: Some(true),
                    eligibility_source: "plan".to_owned(),
                    tasks: vec![
                        repo_row("a|b__repo-1", "a|b"),
                        repo_row("*org*__repo-1", "*org*__repo"),
                        repo_row("`org`__repo-1", "`org`__repo"),
                        repo_row("[org](target)__repo-1", "[org](target)__repo"),
                        repo_row("_org___repo-1", "_org___repo"),
                        ticked,
                    ],
                },
            )]),
            &FidelityPosture::default(),
        );
        let markdown = render_markdown(&report);
        // The pipe is escaped, so the row keeps four cells.
        assert!(
            markdown.contains("| a\\|b | 1 | 1 | 1.0000 |"),
            "{markdown}"
        );
        // Emphasis, code-span, link and flanking-underscore syntax are all
        // neutralised inside the cell, so the label renders as written.
        for escaped in [
            "| \\*org\\*\\_\\_repo | 1 | 1 | 1.0000 |",
            "| \\`org\\`\\_\\_repo | 1 | 1 | 1.0000 |",
            "| \\[org\\](target)\\_\\_repo | 1 | 1 | 1.0000 |",
            "| \\_org\\_\\_\\_repo | 1 | 1 | 1.0000 |",
        ] {
            assert!(
                markdown.contains(escaped),
                "missing {escaped:?}: {markdown}"
            );
        }
        // The backtick is fenced with a longer run, so the span stays intact.
        assert!(markdown.contains("- ``we`ird``: cancelled"), "{markdown}");
        // An ordinary name still renders in a single-backtick span, and a
        // cell with no Markdown-significant character is unchanged.
        assert_eq!(md_code("django__django-16379"), "`django__django-16379`");
        assert_eq!(md_cell("django-django"), "django-django");
        // `_` is escaped even intraword: a leading or trailing run is emphasis,
        // and the label alphabet is unrestricted.
        assert_eq!(md_cell("django__django"), "django\\_\\_django");
        assert_eq!(md_cell("h100\na100"), "h100\\na100");
        assert_eq!(md_cell("h100\ra100"), "h100\\ra100");
        assert_eq!(md_cell("h100\r\na100"), "h100\\r\\na100");
    }

    #[test]
    fn fidelity_caveat_derives_from_the_recorded_posture() {
        // Never a static fidelity claim on Shareable output: it would assert
        // a posture the run may not have used.
        let fresh = FidelityPosture {
            verify: Some("fresh".to_owned()),
        };
        assert_eq!(
            fidelity_caveat(&fresh),
            "fidelity: verification is fresh_verify (a new container plus git apply --index, stronger isolation than Harbor's default SHARED verifier topology); whole-run/leaderboard comparability is not claimed"
        );
        // The serialized in_place spelling prints the record's label, scoped
        // to the tasks the topology claim covers (a task declaring a separate
        // verifier environment resolves SEPARATE in Harbor instead).
        assert_eq!(
            fidelity_caveat(&FidelityPosture {
                verify: Some("in_place".to_owned()),
            }),
            "fidelity: verification is in_place (the agent's own container, Harbor's default SHARED verifier topology for tasks that declare no separate verifier environment); the grader's exposure to agent state matches Harbor's default for those tasks; whole-run/leaderboard comparability is not claimed"
        );
        // A run predating the recorded fields says so, never claims.
        assert_eq!(
            fidelity_caveat(&FidelityPosture::default()),
            "fidelity: verify posture unrecorded; whole-run/leaderboard comparability is not claimed"
        );
        // A waived difference names both arms and keeps the no-leaderboard
        // standing, never the "Harbor harness parity" phrasing.
        let pair = fidelity_caveat_pair(&fresh, &FidelityPosture::default());
        assert!(pair.contains("the arms differ"), "{pair}");
        assert!(pair.contains("fresh_verify"), "{pair}");
        assert!(pair.contains("unrecorded"), "{pair}");
        assert!(
            pair.contains("whole-run/leaderboard comparability is not claimed"),
            "{pair}"
        );
        assert!(!pair.contains("not Harbor harness parity"), "{pair}");
        // From the comparability document: "unknown" reads as unrecorded.
        let recorded = FidelityPosture::from_comparability(&BTreeMap::from([(
            "verify".to_owned(),
            "fresh".to_owned(),
        )]));
        assert_eq!(recorded, fresh);
        assert_eq!(
            FidelityPosture::from_comparability(&BTreeMap::from([(
                "verify".to_owned(),
                "unknown".to_owned(),
            )])),
            FidelityPosture::default()
        );
    }

    #[test]
    fn zero_denominator_rates_render_absent() {
        // A rate with a zero denominator is absent, never 0.0 — an
        // external-agent run carries no model metrics, so its format-error
        // rate has no denominator; a run whose tasks never ran records no
        // repetitions, so its limit-hit rate has none either.
        let mut scored_without_metrics = row("ext", &[true]);
        for rep in &mut scored_without_metrics.repetitions {
            rep.model_calls = None;
            rep.format_errors = None;
        }
        let never_run = ReportTaskRow {
            repetitions: vec![RepetitionRow {
                classification: "infrastructure_failed".to_owned(),
                reason: Some("not_run".to_owned()),
                passed: None,
                reward: None,
                stop: None,
                limit: None,
                model_calls: None,
                format_errors: None,
            }],
            ..row("idle", &[])
        };
        let report = build_report(
            "test",
            BTreeMap::from([
                (
                    "external".to_owned(),
                    ProfileInput {
                        configured_repetitions: 1,
                        journal_complete: Some(true),
                        eligibility_source: "plan".to_owned(),
                        tasks: vec![scored_without_metrics],
                    },
                ),
                (
                    "empty".to_owned(),
                    ProfileInput {
                        configured_repetitions: 1,
                        journal_complete: Some(false),
                        eligibility_source: "plan".to_owned(),
                        tasks: vec![never_run],
                    },
                ),
            ]),
            // The test profiles' rows carry no comparability document: the
            // fidelity caveat renders unrecorded.
            &FidelityPosture::default(),
        );
        // The external profile has scored repetitions but no model calls:
        // format errors absent; the limit rate keeps its denominator.
        let external = &report.profiles["external"];
        assert_eq!(external.format_error_rate.denominator, 0);
        assert_eq!(external.format_error_rate.rate, None);
        assert_eq!(external.limit_hit_rate.rate, Some(0.0));
        // The empty profile recorded no repetitions: both rates absent.
        let empty = &report.profiles["empty"];
        assert_eq!(empty.format_error_rate.rate, None);
        assert_eq!(empty.limit_hit_rate.denominator, 0);
        assert_eq!(empty.limit_hit_rate.rate, None);
        // JSON keeps the field present as null (never 0.0).
        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(
            json["profiles"]["external"]["format_error_rate"]["rate"],
            serde_json::Value::Null
        );
        assert_eq!(
            json["profiles"]["empty"]["limit_hit_rate"]["rate"],
            serde_json::Value::Null
        );
        assert_eq!(
            json["profiles"]["external"]["limit_hit_rate"]["rate"],
            serde_json::json!(0.0)
        );
        // Markdown prints `absent`.
        let markdown = render_markdown(&report);
        assert!(
            markdown.contains("- format errors: 0/0 model calls (absent)"),
            "{markdown}"
        );
        assert!(
            markdown.contains("- limit stops: 0/0 repetitions (absent)"),
            "{markdown}"
        );
        assert!(
            markdown.contains("- limit stops: 0/1 repetitions (0.0000)"),
            "{markdown}"
        );
    }

    /// A non-scored task carrying one classification, so a fixture can put two
    /// different kinds in one task list.
    fn classified(task: &str, classification: &str, reason: &str) -> ReportTaskRow {
        ReportTaskRow {
            repetitions: vec![RepetitionRow {
                classification: classification.to_owned(),
                reason: Some(reason.to_owned()),
                passed: None,
                reward: None,
                stop: None,
                limit: None,
                model_calls: None,
                format_errors: None,
            }],
            ..row(task, &[])
        }
    }

    /// The headline `complete` flag requires no infrastructure failure, no
    /// harness fault, and an affirmative lifecycle close. Unknown lifecycle
    /// evidence is distinct from an incomplete close, but neither is complete.
    /// It qualifies every count in `report.json`, and it is the field a release gate reads as the run's
    /// verdict, so **each limb must be able to make the report incomplete on
    /// its own**, including with scored evidence intact.
    #[test]
    fn each_completeness_limb_makes_the_report_incomplete_on_its_own() {
        let report = |tasks: Vec<ReportTaskRow>, journal_complete: Option<bool>| {
            aggregate_profile(ProfileInput {
                configured_repetitions: 1,
                journal_complete,
                eligibility_source: "plan".to_owned(),
                tasks,
            })
        };

        // The all-clear control: scored evidence and a clean close.
        let clean = report(vec![row("a", &[true])], Some(true));
        assert_eq!(clean.passed, 1);
        assert!(clean.complete, "a clean run must report complete");

        // Limb 1: an infrastructure failure, with the scored evidence intact.
        let failed = report(
            vec![
                row("a", &[true]),
                classified("b", "infrastructure_failed", "container_lost"),
            ],
            Some(true),
        );
        assert_eq!(failed.passed, 1, "the scored task is still counted");
        assert_eq!(failed.infrastructure_failed, 1);
        assert!(
            !failed.complete,
            "an infrastructure failure cannot report complete"
        );

        // Limb 2: a harness fault, with the scored evidence intact.
        let faulted = report(
            vec![
                row("a", &[true]),
                classified("b", "harness_fault", "retire_accounting"),
            ],
            Some(true),
        );
        assert_eq!(faulted.passed, 1, "the scored task is still counted");
        assert_eq!(faulted.harness_faults, 1);
        assert!(!faulted.complete, "a harness fault cannot report complete");

        // Limb 3: a journal that never closed, over exactly the evidence that
        // reported complete above. `read_run_dir` returns `Some(false)` for a
        // torn tail and for a suite plan with no journal at all
        // (`reader.rs`), and `bridge_profile` passes it straight
        // here — so this is the shape a crashed suite reaches the report in.
        let unclosed = report(vec![row("a", &[true])], Some(false));
        assert_eq!(unclosed.passed, 1, "the scored task is still counted");
        assert_eq!(unclosed.infrastructure_failed, 0);
        assert_eq!(unclosed.harness_faults, 0);
        assert!(
            !unclosed.complete,
            "a journal that never closed cannot report complete"
        );
    }

    /// Unknown completeness is its own state: the absence of a lifecycle
    /// record is not affirmative completion. Only `Some(true)` reads complete,
    /// and unknown is printed/serialized distinctly from an incomplete close.
    #[test]
    fn absent_lifecycle_evidence_is_unknown_not_complete() {
        let report = aggregate_profile(ProfileInput {
            configured_repetitions: 1,
            journal_complete: None,
            eligibility_source: "plan".to_owned(),
            tasks: vec![row("a", &[true])],
        });
        assert_eq!(report.passed, 1, "the scored evidence is still counted");
        assert_eq!(report.completion, RunCompletion::Unknown);
        assert!(!report.complete, "unknown must not read complete");
        assert_eq!(
            report.completion.label(),
            "complete: false (completion unknown)"
        );
        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(json["completion"], serde_json::json!("unknown"));
        assert_eq!(json["complete"], serde_json::json!(false));
    }

    #[test]
    fn published_v1_reports_retain_their_recorded_verdict_on_read() {
        for complete in [true, false] {
            let expected = aggregate_profile(ProfileInput {
                configured_repetitions: 1,
                journal_complete: Some(complete),
                eligibility_source: "plan".to_owned(),
                tasks: vec![row("a", &[true])],
            });
            let mut old_profile = serde_json::to_value(&expected).unwrap();
            old_profile.as_object_mut().unwrap().remove("completion");
            let old = serde_json::json!({
                "schema": "aiperf.eval.report/1",
                "aiperf": "published-version",
                "caveats": ["published caveat"],
                "profiles": { "p": old_profile },
            });
            let decoded: RunReport =
                serde_json::from_slice(&serde_json::to_vec(&old).unwrap()).unwrap();
            assert_eq!(decoded.profiles["p"], expected);
            assert_eq!(decoded.aiperf, "published-version");
            assert_eq!(decoded.caveats, vec!["published caveat"]);
            let upgraded = serde_json::to_value(&decoded).unwrap();
            assert_eq!(upgraded["schema"], "aiperf.eval.report/2");
            assert_eq!(upgraded["profiles"]["p"]["complete"], complete);
            assert_eq!(
                upgraded["profiles"]["p"]["completion"],
                if complete { "complete" } else { "incomplete" },
            );
            assert_eq!(
                serde_json::from_value::<RunReport>(upgraded).unwrap(),
                decoded
            );
        }
    }

    /// Only a published v1 report may omit `completion`. A current v2 report
    /// that lost the field recorded a state and is refused instead of being
    /// normalized from `complete`, which would read a recorded `unknown` back
    /// as an affirmative incomplete close.
    #[test]
    fn a_v2_profile_without_completion_is_refused_not_derived() {
        let report = aggregate_profile(ProfileInput {
            configured_repetitions: 1,
            journal_complete: None,
            eligibility_source: "plan".to_owned(),
            tasks: vec![row("a", &[true])],
        });
        assert_eq!(report.completion, RunCompletion::Unknown);
        let mut value = serde_json::to_value(&report).unwrap();
        value.as_object_mut().unwrap().remove("completion");
        let v2 = serde_json::json!({
            "schema": "aiperf.eval.report/2",
            "aiperf": "current-version",
            "caveats": ["current caveat"],
            "profiles": { "p": value.clone() },
        });
        assert!(
            serde_json::from_value::<RunReport>(v2).is_err(),
            "a v2 profile without completion must not be normalized"
        );
        let v1 = serde_json::json!({
            "schema": "aiperf.eval.report/1",
            "aiperf": "published-version",
            "caveats": ["published caveat"],
            "profiles": { "p": value },
        });
        let decoded = serde_json::from_value::<RunReport>(v1).unwrap();
        assert_eq!(decoded.profiles["p"].completion, RunCompletion::Incomplete);
    }

    #[test]
    fn current_report_completion_roundtrips_and_refuses_contradictions() {
        for journal_complete in [Some(true), Some(false), None] {
            let report = build_report(
                "test",
                BTreeMap::from([(
                    "p".to_owned(),
                    ProfileInput {
                        configured_repetitions: 1,
                        journal_complete,
                        eligibility_source: "plan".to_owned(),
                        tasks: vec![row("a", &[true])],
                    },
                )]),
                &FidelityPosture::default(),
            );
            let mut value = serde_json::to_value(&report).unwrap();
            assert_eq!(value["schema"], "aiperf.eval.report/2");
            assert_eq!(
                serde_json::from_value::<RunReport>(value.clone()).unwrap(),
                report,
            );
            value["profiles"]["p"]["complete"] = serde_json::json!(!report.profiles["p"].complete);
            assert!(serde_json::from_value::<RunReport>(value).is_err());
        }
    }

    #[test]
    fn report_decode_keeps_unknown_fields_and_foreign_schemas_strict() {
        let report = build_report("test", BTreeMap::new(), &FidelityPosture::default());
        let mut value = serde_json::to_value(&report).unwrap();
        value["schema"] = serde_json::json!("aiperf.eval.report/999");
        assert!(serde_json::from_value::<RunReport>(value).is_err());
        let mut value = serde_json::to_value(&report).unwrap();
        value["foreign"] = serde_json::json!(true);
        assert!(serde_json::from_value::<RunReport>(value).is_err());
        let profile = aggregate_profile(ProfileInput {
            configured_repetitions: 1,
            journal_complete: Some(true),
            eligibility_source: "plan".to_owned(),
            tasks: vec![row("a", &[true])],
        });
        let mut value = serde_json::to_value(profile).unwrap();
        value["foreign"] = serde_json::json!(true);
        assert!(serde_json::from_value::<ProfileReport>(value).is_err());
    }

    /// The per-repository breakdown (`ProfileReport::by_repo`) is a rollup with
    /// its own denominator (`tasks`), its own threshold rule (a task passes at
    /// `fraction >= 0.5`) and its own population (eligible tasks with at least
    /// one scored repetition). It is written into `report.json`, rendered as a
    /// table in `report.md` (`run_report.rs`) and again in the console
    /// (`summary/document.rs`).
    ///
    /// The only pre-existing assertion that touches it is
    /// `markdown_escapes_task_names_that_carry_markdown_syntax`, which is a
    /// **string** test and gives every repository exactly **one** task at
    /// fraction 1.0. That shape does cover the denominator at its singleton
    /// value — changing the divisor from `tasks` to `tasks + 1` turns its
    /// expected `1.0000` into `0.5000` and fails it — but fraction 1.0 is the
    /// one point where `>= 0.5` and `> 0.5` agree, and a one-task repository
    /// has no averaging to get wrong. So the **threshold boundary** and the
    /// **multi-task mean** were unexercised: reverting the comparison to
    /// `> 0.5` leaves that test green. This fixture is the first with two or
    /// more tasks in one repository and a fraction exactly on the boundary.
    #[test]
    fn the_repository_breakdown_groups_mixed_repos_under_the_pass_rule() {
        let in_repo = |task: &str, repo: &str, passes: &[bool]| ReportTaskRow {
            repo: repo.to_owned(),
            ..row(task, passes)
        };
        let mut ineligible = in_repo("alpha-4", "alpha__one", &[true]);
        ineligible.eligible = Some(false);
        let input = ProfileInput {
            configured_repetitions: 1,
            journal_complete: Some(true),
            eligibility_source: "plan".to_owned(),
            tasks: vec![
                // alpha__one: fractions 1.0, 0.5, 0.0 over three tasks. The 0.5
                // is the boundary case: it passes.
                in_repo("alpha-1", "alpha__one", &[true, true]),
                in_repo("alpha-2", "alpha__one", &[true, false]),
                in_repo("alpha-3", "alpha__one", &[false, false]),
                // An ineligible task never enters the breakdown.
                ineligible,
                // beta__two: fractions 1.0 and 0.25 over two tasks.
                in_repo("beta-1", "beta__two", &[true]),
                in_repo("beta-2", "beta__two", &[false, false, false, true]),
                // gamma__three: eligible, but nothing scored — it counts in
                // `eligible` and contributes no breakdown row.
                ReportTaskRow {
                    repo: "gamma__three".to_owned(),
                    ..classified("gamma-1", "unscored", "no_verifier_input")
                },
            ],
        };
        let report = aggregate_profile(input);

        // The profile-level totals the breakdown must agree with.
        assert_eq!(report.eligible, 6, "the ineligible task is counted out");
        assert_eq!(report.passed, 3, "alpha-1, alpha-2 and beta-1 pass");
        assert_eq!(report.pass_at_1.tasks, 5, "gamma-1 contributes no fraction");
        assert_eq!(report.ineligible_tasks.len(), 1);

        // Two repositories, in BTreeMap order, each with its own denominator.
        let repos: Vec<&str> = report.by_repo.keys().map(String::as_str).collect();
        assert_eq!(
            repos,
            ["alpha__one", "beta__two"],
            "the ineligible and unscored tasks add no repository"
        );
        let alpha = &report.by_repo["alpha__one"];
        assert_eq!(alpha.tasks, 3);
        assert_eq!(alpha.passed, 2, "a 0.5 fraction passes");
        assert_eq!(alpha.pass_at_1, (1.0 + 0.5 + 0.0) / 3.0);
        let beta = &report.by_repo["beta__two"];
        assert_eq!(beta.tasks, 2);
        assert_eq!(beta.passed, 1);
        assert_eq!(beta.pass_at_1, (1.0 + 0.25) / 2.0);

        // The per-repository counts sum to the profile's own count: the two
        // spellings of "passed" cannot drift apart.
        assert_eq!(
            report.by_repo.values().map(|row| row.passed).sum::<usize>(),
            report.passed
        );
        assert_eq!(
            report.by_repo.values().map(|row| row.tasks).sum::<usize>(),
            report.pass_at_1.tasks
        );

        // The Markdown table carries both rows with the pinned four-decimal
        // form, and never the repository that contributed nothing.
        let markdown = render_markdown(&build_report(
            "test",
            BTreeMap::from([(
                "p".to_owned(),
                ProfileInput {
                    configured_repetitions: 1,
                    journal_complete: Some(true),
                    eligibility_source: "plan".to_owned(),
                    tasks: vec![
                        in_repo("alpha-1", "alpha__one", &[true, true]),
                        in_repo("alpha-2", "alpha__one", &[true, false]),
                        in_repo("alpha-3", "alpha__one", &[false, false]),
                        in_repo("beta-1", "beta__two", &[true]),
                        in_repo("beta-2", "beta__two", &[false, false, false, true]),
                    ],
                },
            )]),
            &FidelityPosture::default(),
        ));
        assert!(
            markdown.contains("| repository | tasks | passed | pass@1 |"),
            "{markdown}"
        );
        assert!(
            markdown.contains("| alpha\\_\\_one | 3 | 2 | 0.5000 |"),
            "{markdown}"
        );
        assert!(
            markdown.contains("| beta\\_\\_two | 2 | 1 | 0.6250 |"),
            "{markdown}"
        );
        assert!(!markdown.contains("gamma"), "{markdown}");
    }
}
