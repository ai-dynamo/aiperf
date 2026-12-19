// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Closed, bounded planner/v2 protocol vocabulary.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};

pub mod qmc;

/// Cross-language digest JSON, version 1: sorted keys, literal UTF-8, compact
/// containers, decimal integers and finite binary64 numbers in scientific
/// notation with exactly 16 fractional digits and an unpadded signed exponent.
/// Integer and floating-point representations (including negative zero) remain
/// distinct. This is a digest format, not the planner frame encoder.
pub fn canonical_digest_json(value: &serde_json::Value) -> Vec<u8> {
    fn write(value: &serde_json::Value, out: &mut String) {
        use serde_json::Value;
        use std::fmt::Write as _;
        match value {
            Value::Null => out.push_str("null"),
            Value::Bool(value) => out.push_str(if *value { "true" } else { "false" }),
            Value::Number(number) if number.is_f64() => {
                // serde_json::Number contains only finite binary64 values.
                let formatted = format!("{:.16e}", number.as_f64().unwrap_or_default());
                let (mantissa, exponent) = formatted.split_once('e').unwrap_or((&formatted, "0"));
                let exponent = exponent.parse::<i32>().unwrap_or_default();
                let _ = write!(out, "{mantissa}e{exponent}");
            }
            Value::Number(number) => {
                let _ = write!(out, "{number}");
            }
            Value::String(value) => {
                // Encoding a string into memory cannot fail.
                out.push_str(&serde_json::to_string(value).unwrap_or_default());
            }
            Value::Array(values) => {
                out.push('[');
                for (index, value) in values.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    write(value, out);
                }
                out.push(']');
            }
            Value::Object(values) => {
                out.push('{');
                let sorted = values.iter().collect::<BTreeMap<_, _>>();
                for (index, (key, value)) in sorted.into_iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    write(&Value::String(key.clone()), out);
                    out.push(':');
                    write(value, out);
                }
                out.push('}');
            }
        }
    }
    let mut output = String::new();
    write(value, &mut output);
    output.into_bytes()
}

/// The only protocol version accepted by the native planner supervisor.
pub const PROTOCOL_VERSION: u32 = 2;
/// Maximum UTF-8 JSON payload for one newline-delimited planner frame.
pub const MAX_FRAME_BYTES: usize = 1024 * 1024;

/// A planner request decoded from one newline-delimited JSON object.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum PlannerRequest {
    /// Establishes the private session before any policy request.
    Init(InitRequest),
    /// Requests one proposal for a Rust-allocated trial identity.
    Ask(AskRequest),
    /// Supplies one native terminal outcome for an accepted suggestion.
    Tell(TellRequest),
    /// Starts ordered durable-history replay.
    RestoreBegin(SessionRequest),
    /// Replays one completed terminal trial.
    RestoreTrial(RestoreTrialRequest),
    /// Finishes ordered durable-history replay.
    RestoreComplete(SessionRequest),
    /// Requests orderly helper teardown.
    Shutdown(SessionRequest),
}

/// A request correlated to one initialized planner session.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SessionRequest {
    /// Protocol version selected by Rust.
    pub protocol_version: u32,
    /// Rust-generated request identity.
    pub request_id: String,
    /// Rust-generated session identity.
    pub session_id: String,
}

/// One durable trial replayed in order during session recovery.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RestoreTrialRequest {
    /// Protocol version selected by Rust.
    pub protocol_version: u32,
    /// Rust-generated request identity.
    pub request_id: String,
    /// Rust-generated session identity.
    pub session_id: String,
    /// Rust-generated trial identity.
    pub trial_id: String,
    /// Durable native terminal state.
    pub state: SearchCandidateState,
    /// Native-validated parameter assignment.
    pub parameters: BTreeMap<String, serde_json::Value>,
    /// Finite complete-trial objectives.
    pub objectives: Option<BTreeMap<String, f64>>,
    /// Normalized complete-trial constraints: the per-key mean over the cell's
    /// measured trials. This pooled value feeds the sampler and the margins.
    pub constraint_violations: Option<BTreeMap<String, Option<f64>>>,
    /// The cell's per-trial normalized constraints, one map per successful
    /// trial that produced the pooled values. A cell is feasible when at least
    /// one of them satisfies every SLA filter (the oracle's
    /// `iteration_feasibility`), which the pooled mean cannot express.
    /// Required and non-empty for a complete outcome; absent otherwise.
    pub trial_constraint_violations: Option<Vec<BTreeMap<String, Option<f64>>>>,
}

/// A planner response decoded from one newline-delimited JSON object.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum PlannerResponse {
    /// Identifies a compatible helper after session initialization.
    Ready(ReadyResponse),
    /// A policy proposal constrained to Rust's initialized dimensions.
    Suggestion(SuggestionResponse),
    /// Confirms a terminal outcome or orderly shutdown.
    Acknowledged(AcknowledgedResponse),
    /// Ends result-dependent policy while Rust retains scheduling authority.
    SearchComplete(SearchCompleteResponse),
    /// Confirms recovery with the helper's deterministic history digest.
    RestoreComplete(RestoreCompleteResponse),
    /// A typed policy rejection correlated to one Rust request.
    Error(PlannerErrorResponse),
}

/// A helper policy error that is distinct from a malformed protocol frame.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PlannerErrorResponse {
    /// Protocol version echoed by the helper.
    pub protocol_version: u32,
    /// Rust-generated request identity echoed by the helper.
    pub request_id: String,
    /// Rust-generated session identity echoed by the helper.
    pub session_id: String,
    /// Stable helper error classification.
    pub code: String,
    /// Redacted bounded diagnostic for the native control plane.
    pub message: String,
}

/// Final helper response after ordered history replay.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RestoreCompleteResponse {
    /// Protocol version echoed by the helper.
    pub protocol_version: u32,
    /// Rust-generated request identity echoed by the helper.
    pub request_id: String,
    /// Rust-generated session identity echoed by the helper.
    pub session_id: String,
    /// Deterministic digest of restored terminal history.
    pub history_digest: String,
}

/// One native terminal trial outcome supplied to the helper.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TellRequest {
    /// Protocol version selected by Rust.
    pub protocol_version: u32,
    /// Rust-generated request identity.
    pub request_id: String,
    /// Rust-generated session identity.
    pub session_id: String,
    /// Rust-generated trial identity.
    pub trial_id: String,
    /// Durable native terminal state.
    pub state: SearchCandidateState,
    /// Finite complete-trial objectives.
    pub objectives: Option<BTreeMap<String, f64>>,
    /// Normalized complete-trial constraints: the per-key mean over the cell's
    /// measured trials. This pooled value feeds the sampler and the margins.
    pub constraint_violations: Option<BTreeMap<String, Option<f64>>>,
    /// The cell's per-trial normalized constraints; see
    /// [`RestoreTrialRequest::trial_constraint_violations`].
    pub trial_constraint_violations: Option<Vec<BTreeMap<String, Option<f64>>>>,
}

/// State for an accepted trial.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchCandidateState {
    Complete,
    Failed,
    Pruned,
}

/// Helper acknowledgement for a Rust-correlated request.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AcknowledgedResponse {
    /// Protocol version echoed by the helper.
    pub protocol_version: u32,
    /// Rust-generated request identity echoed by the helper.
    pub request_id: String,
    /// Rust-generated session identity echoed by the helper.
    pub session_id: String,
    /// Trial identity for a trial-scoped request; absent for the session-scoped
    /// restore_begin and shutdown acknowledgements.
    pub trial_id: Option<String>,
}

/// Bias-corrected and accelerated (BCa) bootstrap confidence interval for the
/// binding boundary margin, computed by SciPy's `bootstrap` in the replicate
/// phase. It is not the plain percentile method: BCa corrects for bias and
/// skew, which is why it is undefined on a zero-variance sample.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BoundaryConfidenceInterval {
    /// Lower 95% confidence bound.
    pub lo: f64,
    /// Upper 95% confidence bound.
    pub hi: f64,
}

/// Helper terminal policy decision.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SearchCompleteResponse {
    /// Protocol version echoed by the helper.
    pub protocol_version: u32,
    /// Rust-generated request identity echoed by the helper.
    pub request_id: String,
    /// Rust-generated session identity echoed by the helper.
    pub session_id: String,
    /// Stable helper reason for ending result-dependent policy.
    pub reason: String,
    /// Planner-latched smooth-isotonic boundary classification (`smooth` or
    /// `cliff`). Present only when the smooth-isotonic policy latched one; the
    /// oracle projects it into `search_history.json`'s `boundary_summary`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary_type: Option<String>,
    /// Planner-latched smooth-isotonic binding SLO key (the constraint with the
    /// worst sigma-normalized margin at termination). Present only when the
    /// smooth-isotonic policy latched one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binding_constraint: Option<String>,
    /// Bootstrap interval computed by the smooth-isotonic replicate phase.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary_ci: Option<BoundaryConfidenceInterval>,
}

/// A request for one helper proposal.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AskRequest {
    /// Protocol version selected by Rust.
    pub protocol_version: u32,
    /// Rust-generated request identity.
    pub request_id: String,
    /// Rust-generated session identity.
    pub session_id: String,
    /// Rust-generated trial identity.
    pub trial_id: String,
}

/// A validated-candidate response awaiting native dimensional validation.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SuggestionResponse {
    /// Protocol version echoed by the helper.
    pub protocol_version: u32,
    /// Rust-generated request identity echoed by the helper.
    pub request_id: String,
    /// Rust-generated session identity echoed by the helper.
    pub session_id: String,
    /// Rust-generated trial identity echoed by the helper.
    pub trial_id: String,
    /// Proposed canonical dimension values.
    pub parameters: BTreeMap<String, serde_json::Value>,
}

/// The helper identity and dependency report returned after initialization.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ReadyResponse {
    /// Protocol version echoed by the helper.
    pub protocol_version: u32,
    /// Rust-generated request identity echoed by the helper.
    pub request_id: String,
    /// Rust-generated session identity echoed by the helper.
    pub session_id: String,
    /// Immutable helper build identity used for resume validation.
    pub build_identity: String,
    /// Exact dependency versions used by policy code.
    pub dependencies: BTreeMap<String, String>,
}

/// The first message in every planner session.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct InitRequest {
    /// Protocol version selected by Rust.
    pub protocol_version: u32,
    /// Rust-generated request identity.
    pub request_id: String,
    /// Rust-generated session identity.
    pub session_id: String,
    /// Bundled dynamic policy selected by the native control plane.
    pub planner: String,
    /// Planner-specific policy values, interpreted only by the helper.
    pub planner_config: BTreeMap<String, serde_json::Value>,
    /// Deterministic session seed chosen by Rust.
    pub seed: u64,
    /// Search-space dimensions that bound all helper proposals.
    pub dimensions: Vec<Dimension>,
    /// Objective and normalized-constraint values sent in terminal outcomes.
    pub observation_schema: ObservationSchema,
}

/// One Rust-validated dynamic-search dimension.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Dimension {
    /// An inclusive integral interval.
    Int {
        /// Canonical path in the native partial plan.
        path: String,
        /// Inclusive lower bound.
        lo: i64,
        /// Inclusive upper bound.
        hi: i64,
        /// Whether the planner samples on a logarithmic scale.
        log: bool,
    },
    /// An inclusive finite real interval.
    Float {
        /// Canonical path in the native partial plan.
        path: String,
        /// Inclusive lower bound.
        lo: f64,
        /// Inclusive upper bound.
        hi: f64,
        /// Whether the planner samples on a logarithmic scale.
        log: bool,
    },
    /// One value from an ordered finite choice set.
    Categorical {
        /// Canonical path in the native partial plan.
        path: String,
        /// Values permitted by the native authored space.
        values: Vec<String>,
    },
}

/// All observations a helper may use as result-dependent policy input.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ObservationSchema {
    /// Ordered objective vector.
    pub objectives: Vec<Objective>,
    /// Ordered normalized constraint definitions.
    pub constraints: Vec<Constraint>,
}

/// One objective value produced by Rust.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Objective {
    /// Stable native observation key. This includes the statistic so two
    /// objectives over one metric cannot collide.
    pub name: String,
    /// Native summary metric tag.
    pub metric: String,
    /// Native summary statistic selected for the metric.
    pub stat: ObservationStat,
    /// Optimization direction declared by the authored search.
    pub direction: ObjectiveDirection,
    /// Optional authored Pareto reference point. The helper auto-derives a
    /// reference for an objective when this is absent.
    pub threshold: Option<f64>,
}

/// One Rust-evaluated SLA constraint supplied to the helper.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Constraint {
    /// Stable key used in terminal constraint maps.
    pub key: String,
    /// Native summary metric tag.
    pub metric: String,
    /// Native summary statistic selected for the metric.
    pub stat: ObservationStat,
    /// Comparison used to calculate the signed violation.
    #[serde(rename = "operator")]
    pub operator: ConstraintOperator,
    /// Finite comparison threshold.
    pub threshold: f64,
    /// Optional ordered SLA tier label.
    pub tier: Option<String>,
}

/// Statistic read from the finalized native summary.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservationStat {
    Avg,
    Min,
    Max,
    P1,
    P5,
    P10,
    P25,
    P50,
    P75,
    P90,
    P95,
    P99,
}

/// Closed SLA comparison vocabulary.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ConstraintOperator {
    Lt,
    Le,
    Gt,
    Ge,
    /// Exact equality; Rust reports the absolute distance from the threshold.
    Eq,
}

/// Whether a larger or smaller objective value is preferred.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectiveDirection {
    /// Prefer larger finite values.
    Maximize,
    /// Prefer smaller finite values.
    Minimize,
}

/// Decode one bounded planner request.
pub fn decode_request(line: &[u8]) -> Result<PlannerRequest, ProtocolError> {
    if line.len() > MAX_FRAME_BYTES {
        return Err(ProtocolError::FrameTooLarge {
            actual: line.len(),
            maximum: MAX_FRAME_BYTES,
        });
    }
    reject_duplicate_json_keys(line)?;
    let request = serde_json::from_slice::<PlannerRequest>(line)?;
    if let PlannerRequest::Init(init) = &request {
        validate_observation_schema(&init.observation_schema)?;
    }
    if let PlannerRequest::Tell(tell) = &request {
        validate_terminal_outcome(
            &tell.state,
            tell.objectives.as_ref(),
            tell.constraint_violations.as_ref(),
        )?;
        validate_terminal_trials(&tell.state, tell.trial_constraint_violations.as_deref())?;
    }
    if let PlannerRequest::RestoreTrial(trial) = &request {
        validate_terminal_outcome(
            &trial.state,
            trial.objectives.as_ref(),
            trial.constraint_violations.as_ref(),
        )?;
        validate_terminal_trials(&trial.state, trial.trial_constraint_violations.as_deref())?;
    }
    match &request {
        PlannerRequest::Init(init) if init.protocol_version != PROTOCOL_VERSION => {
            Err(ProtocolError::UnsupportedVersion(init.protocol_version))
        }
        PlannerRequest::Ask(ask) if ask.protocol_version != PROTOCOL_VERSION => {
            Err(ProtocolError::UnsupportedVersion(ask.protocol_version))
        }
        PlannerRequest::Tell(tell) if tell.protocol_version != PROTOCOL_VERSION => {
            Err(ProtocolError::UnsupportedVersion(tell.protocol_version))
        }
        PlannerRequest::RestoreBegin(request)
        | PlannerRequest::RestoreComplete(request)
        | PlannerRequest::Shutdown(request)
            if request.protocol_version != PROTOCOL_VERSION =>
        {
            Err(ProtocolError::UnsupportedVersion(request.protocol_version))
        }
        PlannerRequest::RestoreTrial(request) if request.protocol_version != PROTOCOL_VERSION => {
            Err(ProtocolError::UnsupportedVersion(request.protocol_version))
        }
        PlannerRequest::Init(_)
        | PlannerRequest::Ask(_)
        | PlannerRequest::Tell(_)
        | PlannerRequest::RestoreBegin(_)
        | PlannerRequest::RestoreTrial(_)
        | PlannerRequest::RestoreComplete(_)
        | PlannerRequest::Shutdown(_) => Ok(request),
    }
}

/// Verify the ordered initialization schema is complete and unambiguous.
pub fn validate_observation_schema(schema: &ObservationSchema) -> Result<(), ProtocolError> {
    if schema.objectives.is_empty() {
        return Err(ProtocolError::InvalidSchema(
            "at least one objective is required",
        ));
    }
    let objective_keys = schema
        .objectives
        .iter()
        .map(|objective| objective.name.as_str())
        .collect::<BTreeSet<_>>();
    if objective_keys.len() != schema.objectives.len()
        || schema.objectives.iter().any(|objective| {
            objective.name.is_empty()
                || objective.metric.is_empty()
                || objective.name
                    != format!(
                        "{}:{}",
                        objective.metric,
                        observation_stat_name(&objective.stat)
                    )
                || objective.threshold.is_some_and(|value| !value.is_finite())
        })
    {
        return Err(ProtocolError::InvalidSchema(
            "objectives require unique canonical metric:stat names and finite thresholds",
        ));
    }
    let constraint_keys = schema
        .constraints
        .iter()
        .map(|constraint| constraint.key.as_str())
        .collect::<BTreeSet<_>>();
    if constraint_keys.len() != schema.constraints.len()
        || schema.constraints.iter().any(|constraint| {
            constraint.key.is_empty()
                || constraint.metric.is_empty()
                || !constraint.threshold.is_finite()
                || constraint.tier.as_ref().is_some_and(String::is_empty)
        })
    {
        return Err(ProtocolError::InvalidSchema(
            "constraints require unique keys, metrics, finite thresholds, and non-empty tiers",
        ));
    }
    Ok(())
}

/// Verify a terminal observation matches the initialized schema exactly.
pub fn validate_observations(
    schema: &ObservationSchema,
    state: &SearchCandidateState,
    objectives: Option<&BTreeMap<String, f64>>,
    constraints: Option<&BTreeMap<String, Option<f64>>>,
) -> Result<(), ProtocolError> {
    validate_terminal_outcome(state, objectives, constraints)?;
    if !matches!(state, SearchCandidateState::Complete) {
        return Ok(());
    }
    let expected_objectives = schema
        .objectives
        .iter()
        .map(|objective| objective.name.as_str())
        .collect::<BTreeSet<_>>();
    let Some(objectives) = objectives else {
        return Err(ProtocolError::InvalidOutcome(
            "complete state requires objectives",
        ));
    };
    let actual_objectives = objectives
        .keys()
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    let expected_constraints = schema
        .constraints
        .iter()
        .map(|constraint| constraint.key.as_str())
        .collect::<BTreeSet<_>>();
    let Some(constraints) = constraints else {
        return Err(ProtocolError::InvalidOutcome(
            "complete state requires constraint_violations",
        ));
    };
    let actual_constraints = constraints
        .keys()
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    if expected_objectives != actual_objectives || expected_constraints != actual_constraints {
        return Err(ProtocolError::InvalidOutcome(
            "complete observation keys must exactly match the initialized schema",
        ));
    }
    Ok(())
}

/// The summary-statistic spelling an observation-schema statistic scores
/// (the same tag space as the headline's `<metric>.<stat>` flattening).
#[must_use]
pub fn observation_stat_name(stat: &ObservationStat) -> &'static str {
    match stat {
        ObservationStat::Avg => "avg",
        ObservationStat::Min => "min",
        ObservationStat::Max => "max",
        ObservationStat::P1 => "p1",
        ObservationStat::P5 => "p5",
        ObservationStat::P10 => "p10",
        ObservationStat::P25 => "p25",
        ObservationStat::P50 => "p50",
        ObservationStat::P75 => "p75",
        ObservationStat::P90 => "p90",
        ObservationStat::P95 => "p95",
        ObservationStat::P99 => "p99",
    }
}

/// Serialize one request into its bounded one-line JSON representation.
pub fn encode_request(request: &PlannerRequest) -> Result<Vec<u8>, ProtocolError> {
    encode_frame(request)
}

/// Verify the per-trial constraint maps that accompany a terminal outcome have
/// the shape the state allows: a complete outcome carries at least one finite
/// map, and a failed or pruned one carries none.
fn validate_terminal_trials(
    state: &SearchCandidateState,
    trials: Option<&[BTreeMap<String, Option<f64>>]>,
) -> Result<(), ProtocolError> {
    match (state, trials) {
        (SearchCandidateState::Complete, Some(trials)) if !trials.is_empty() => {
            if trials
                .iter()
                .any(|trial| trial.values().flatten().any(|value| !value.is_finite()))
            {
                return Err(ProtocolError::InvalidOutcome(
                    "complete state requires finite per-trial observations",
                ));
            }
            Ok(())
        }
        (SearchCandidateState::Complete, _) => Err(ProtocolError::InvalidOutcome(
            "complete state requires trial_constraint_violations",
        )),
        (SearchCandidateState::Failed | SearchCandidateState::Pruned, Some(_)) => Err(
            ProtocolError::InvalidOutcome("failed or pruned state must not carry observations"),
        ),
        (SearchCandidateState::Failed | SearchCandidateState::Pruned, None) => Ok(()),
    }
}

/// Verify a terminal outcome's per-trial constraint maps match the initialized
/// schema exactly: every map names every schema constraint, and no other key.
pub fn validate_trial_constraints(
    schema: &ObservationSchema,
    state: &SearchCandidateState,
    trials: Option<&[BTreeMap<String, Option<f64>>]>,
) -> Result<(), ProtocolError> {
    validate_terminal_trials(state, trials)?;
    let expected = schema
        .constraints
        .iter()
        .map(|constraint| constraint.key.as_str())
        .collect::<BTreeSet<_>>();
    for trial in trials.unwrap_or_default() {
        let actual = trial.keys().map(String::as_str).collect::<BTreeSet<_>>();
        if actual != expected {
            return Err(ProtocolError::InvalidOutcome(
                "per-trial observation keys must exactly match the initialized schema",
            ));
        }
    }
    Ok(())
}

fn validate_terminal_outcome(
    state: &SearchCandidateState,
    objectives: Option<&BTreeMap<String, f64>>,
    constraints: Option<&BTreeMap<String, Option<f64>>>,
) -> Result<(), ProtocolError> {
    match state {
        SearchCandidateState::Complete => {
            let Some(objectives) = objectives else {
                return Err(ProtocolError::InvalidOutcome(
                    "complete state requires objectives",
                ));
            };
            let Some(constraints) = constraints else {
                return Err(ProtocolError::InvalidOutcome(
                    "complete state requires constraint_violations",
                ));
            };
            if objectives.values().any(|value| !value.is_finite())
                || constraints
                    .values()
                    .flatten()
                    .any(|value| !value.is_finite())
            {
                return Err(ProtocolError::InvalidOutcome(
                    "complete state requires finite observations",
                ));
            }
            Ok(())
        }
        SearchCandidateState::Failed | SearchCandidateState::Pruned
            if objectives.is_some() || constraints.is_some() =>
        {
            Err(ProtocolError::InvalidOutcome(
                "failed or pruned state must not carry observations",
            ))
        }
        SearchCandidateState::Failed | SearchCandidateState::Pruned => Ok(()),
    }
}

/// Decode one bounded planner response.
pub fn decode_response(line: &[u8]) -> Result<PlannerResponse, ProtocolError> {
    if line.len() > MAX_FRAME_BYTES {
        return Err(ProtocolError::FrameTooLarge {
            actual: line.len(),
            maximum: MAX_FRAME_BYTES,
        });
    }
    reject_duplicate_json_keys(line)?;
    let response = serde_json::from_slice::<PlannerResponse>(line)?;
    match &response {
        PlannerResponse::Ready(ready) if ready.protocol_version != PROTOCOL_VERSION => {
            Err(ProtocolError::UnsupportedVersion(ready.protocol_version))
        }
        PlannerResponse::Suggestion(suggestion)
            if suggestion.protocol_version != PROTOCOL_VERSION =>
        {
            Err(ProtocolError::UnsupportedVersion(
                suggestion.protocol_version,
            ))
        }
        PlannerResponse::Acknowledged(acknowledged)
            if acknowledged.protocol_version != PROTOCOL_VERSION =>
        {
            Err(ProtocolError::UnsupportedVersion(
                acknowledged.protocol_version,
            ))
        }
        PlannerResponse::SearchComplete(complete)
            if complete.protocol_version != PROTOCOL_VERSION =>
        {
            Err(ProtocolError::UnsupportedVersion(complete.protocol_version))
        }
        PlannerResponse::Error(error) if error.protocol_version != PROTOCOL_VERSION => {
            Err(ProtocolError::UnsupportedVersion(error.protocol_version))
        }
        PlannerResponse::RestoreComplete(complete)
            if complete.protocol_version != PROTOCOL_VERSION =>
        {
            Err(ProtocolError::UnsupportedVersion(complete.protocol_version))
        }
        PlannerResponse::Ready(_)
        | PlannerResponse::Suggestion(_)
        | PlannerResponse::Acknowledged(_)
        | PlannerResponse::SearchComplete(_)
        | PlannerResponse::Error(_)
        | PlannerResponse::RestoreComplete(_) => Ok(response),
    }
}

/// Verify a helper proposal is exactly one legal assignment in Rust's initialized domain.
pub fn validate_suggestion(
    dimensions: &[Dimension],
    parameters: &BTreeMap<String, serde_json::Value>,
) -> Result<(), ProtocolError> {
    let expected: BTreeSet<_> = dimensions.iter().map(Dimension::path).collect();
    let actual: BTreeSet<_> = parameters.keys().map(String::as_str).collect();
    if expected != actual {
        return Err(ProtocolError::InvalidSuggestion(
            "parameter keys must exactly match initialized dimensions".into(),
        ));
    }
    for dimension in dimensions {
        let Some(value) = parameters.get(dimension.path()) else {
            return Err(ProtocolError::InvalidSuggestion(
                "parameter keys must exactly match initialized dimensions".into(),
            ));
        };
        match dimension {
            Dimension::Int { lo, hi, .. }
                if value
                    .as_i64()
                    .is_some_and(|value| value >= *lo && value <= *hi) => {}
            Dimension::Float { lo, hi, .. }
                if value
                    .as_f64()
                    .is_some_and(|value| value.is_finite() && value >= *lo && value <= *hi) => {}
            Dimension::Categorical { values, .. }
                if value
                    .as_str()
                    .is_some_and(|value| values.iter().any(|candidate| candidate == value)) => {}
            _ => {
                return Err(ProtocolError::InvalidSuggestion(format!(
                    "invalid value for dimension {}",
                    dimension.path()
                )));
            }
        }
    }
    Ok(())
}

impl Dimension {
    fn path(&self) -> &str {
        match self {
            Self::Int { path, .. } | Self::Float { path, .. } | Self::Categorical { path, .. } => {
                path
            }
        }
    }
}

fn encode_frame<T: Serialize>(value: &T) -> Result<Vec<u8>, ProtocolError> {
    let frame = serde_json::to_vec(value).map_err(ProtocolError::Encode)?;
    if frame.len() > MAX_FRAME_BYTES {
        return Err(ProtocolError::FrameTooLarge {
            actual: frame.len(),
            maximum: MAX_FRAME_BYTES,
        });
    }
    Ok(frame)
}

fn reject_duplicate_json_keys(line: &[u8]) -> Result<(), ProtocolError> {
    let mut deserializer = serde_json::Deserializer::from_slice(line);
    serde::de::DeserializeSeed::deserialize(NoDuplicateJson, &mut deserializer)?;
    deserializer.end()?;
    Ok(())
}

struct NoDuplicateJson;

impl<'de> serde::de::DeserializeSeed<'de> for NoDuplicateJson {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(NoDuplicateJsonVisitor)
    }
}

struct NoDuplicateJsonVisitor;

impl<'de> serde::de::Visitor<'de> for NoDuplicateJsonVisitor {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON value without duplicate object keys")
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(())
    }

    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(())
    }

    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(())
    }

    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(())
    }

    fn visit_str<E>(self, _: &str) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(())
    }

    fn visit_none<E>(self) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(())
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(())
    }

    fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::SeqAccess<'de>,
    {
        while sequence.next_element_seed(NoDuplicateJson)?.is_some() {}
        Ok(())
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::MapAccess<'de>,
    {
        let mut keys = BTreeSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if !keys.insert(key.clone()) {
                return Err(serde::de::Error::custom(format!(
                    "duplicate JSON object key {key:?}"
                )));
            }
            map.next_value_seed(NoDuplicateJson)?;
        }
        Ok(())
    }
}

/// A planner protocol decoding failure.
#[derive(Debug, thiserror::Error)]
pub enum ProtocolError {
    /// An initialized observation schema is incomplete or ambiguous.
    #[error("invalid planner observation schema: {0}")]
    InvalidSchema(&'static str),
    /// A helper proposal was outside the native initialized search domain.
    #[error("invalid planner suggestion: {0}")]
    InvalidSuggestion(String),
    /// A terminal outcome does not match its declared trial state.
    #[error("invalid terminal planner outcome: {0}")]
    InvalidOutcome(&'static str),
    /// A peer exceeded the protocol's fixed frame bound.
    #[error("planner frame has {actual} bytes, exceeding the {maximum}-byte limit")]
    FrameTooLarge {
        /// Observed byte count.
        actual: usize,
        /// Maximum accepted byte count.
        maximum: usize,
    },
    /// JSON did not form a closed planner request.
    #[error("invalid planner request: {0}")]
    Decode(#[from] serde_json::Error),
    /// A native value could not be represented as protocol JSON.
    #[error("could not encode planner protocol frame: {0}")]
    Encode(serde_json::Error),
    /// The peer selected a protocol Rust does not implement.
    #[error("unsupported planner protocol version {0}")]
    UnsupportedVersion(u32),
}

#[cfg(test)]
mod tests {
    #[test]
    fn canonical_digest_json_pins_utf8_and_numeric_edges() {
        let input = serde_json::json!({"é": "漢\n", "numbers": [1, 1.0, -0.0, 0.5, 1e20, f64::from_bits(1), f64::MAX]});
        assert_eq!(
            String::from_utf8(super::canonical_digest_json(&input)).unwrap(),
            "{\"numbers\":[1,1.0000000000000000e0,-0.0000000000000000e0,5.0000000000000000e-1,1.0000000000000000e20,4.9406564584124654e-324,1.7976931348623157e308],\"é\":\"漢\\n\"}"
        );
    }

    #[test]
    fn canonical_digest_json_pins_rounding_tie_and_finite_type_domain() {
        let tie = serde_json::json!(1398641763891450.2);
        assert_eq!(
            String::from_utf8(super::canonical_digest_json(&tie)).unwrap(),
            "1.3986417638914502e15"
        );
        assert!(serde_json::Number::from_f64(f64::NAN).is_none());
        assert!(serde_json::Number::from_f64(f64::INFINITY).is_none());
    }

    use super::{PlannerRequest, PlannerResponse, decode_request};
    use std::collections::BTreeMap;

    #[test]
    fn init_request_decodes_only_the_closed_v2_shape() {
        let request = decode_request(
            br#"{
                "protocol_version":2,
                "op":"init",
                "request_id":"request-1",
                "session_id":"session-1",
                "planner":"optuna",
                "planner_config":{},
                "seed":42,
                "dimensions":[],
                "observation_schema":{"objectives":[],"constraints":[]},
                "ignored":true
            }"#,
        );

        assert!(request.is_err(), "unknown init keys must fail closed");
    }

    #[test]
    fn duplicate_keys_are_rejected_even_when_the_key_is_known() {
        let request = decode_request(
            br#"{"protocol_version":2,"op":"ask","request_id":"request-1","request_id":"request-2","session_id":"session-1","trial_id":"trial-1"}"#,
        );
        let response = super::decode_response(
            br#"{"protocol_version":2,"op":"suggestion","request_id":"request-1","session_id":"session-1","trial_id":"trial-1","parameters":{"x":1,"x":2}}"#,
        );

        assert!(request.is_err(), "duplicate request keys must fail closed");
        assert!(
            response.is_err(),
            "nested duplicate response keys must fail closed"
        );
    }

    #[test]
    fn native_requests_serialize_to_a_single_bounded_json_object() {
        let request = super::PlannerRequest::Ask(super::AskRequest {
            protocol_version: super::PROTOCOL_VERSION,
            request_id: "request-1".into(),
            session_id: "session-1".into(),
            trial_id: "trial-1".into(),
        });

        let encoded = super::encode_request(&request).expect("request must encode");
        assert!(!encoded.contains(&b'\n'));
        assert_eq!(
            decode_request(&encoded).expect("encoded request must decode"),
            request
        );
    }

    #[test]
    fn suggestion_must_exactly_match_the_initialized_domain() {
        let dimensions = vec![
            super::Dimension::Int {
                path: "x".into(),
                lo: 1,
                hi: 3,
                log: false,
            },
            super::Dimension::Categorical {
                path: "mode".into(),
                values: vec!["a".into(), "b".into()],
            },
        ];
        let good = serde_json::json!({"x": 2, "mode": "a"});
        let extra = serde_json::json!({"x": 2, "mode": "a", "other": 1});
        let invalid = serde_json::json!({"x": 4, "mode": "a"});

        let map = |value: &serde_json::Value| {
            value
                .as_object()
                .expect("test values are objects")
                .iter()
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect()
        };
        assert!(super::validate_suggestion(&dimensions, &map(&good)).is_ok());
        assert!(super::validate_suggestion(&dimensions, &map(&extra)).is_err());
        assert!(super::validate_suggestion(&dimensions, &map(&invalid)).is_err());
    }

    #[test]
    fn init_request_requires_the_complete_typed_session_contract() {
        let request = decode_request(
            br#"{
                "protocol_version":2,
                "op":"init",
                "request_id":"request-1",
                "session_id":"session-1",
                "planner":"optuna",
                "planner_config":{"sampler":"tpe","n_initial_points":8},
                "seed":42,
                "dimensions":[{"path":"phases.profiling.concurrency","kind":"int","lo":1,"hi":1024,"log":true}],
                "observation_schema":{
                    "objectives":[{"name":"output_token_throughput:avg","metric":"output_token_throughput","stat":"avg","direction":"maximize","threshold":null}],
                    "constraints":[{"key":"sla:time_to_first_token:p95:lt:200","metric":"time_to_first_token","stat":"p95","operator":"lt","threshold":200.0,"tier":null}]
                }
            }"#,
        );

        assert!(
            request.is_ok(),
            "complete init request must decode: {request:?}"
        );
    }

    #[test]
    fn init_request_decodes_objective_thresholds_and_equality_constraints() {
        let request = decode_request(
            br#"{
                "protocol_version":2,
                "op":"init",
                "request_id":"request-1",
                "session_id":"session-1",
                "planner":"optuna",
                "planner_config":{"sampler":"tpe","n_initial_points":2},
                "seed":42,
                "dimensions":[{"path":"phases.profiling.concurrency","kind":"int","lo":1,"hi":8,"log":true}],
                "observation_schema":{
                    "objectives":[{"name":"throughput:avg","metric":"throughput","stat":"avg","direction":"maximize","threshold":100.0}],
                    "constraints":[{"key":"outcome:request_rate:eq:42","metric":"request_rate","stat":"avg","operator":"eq","threshold":42.0,"tier":null}]
                }
            }"#,
        );

        let Ok(PlannerRequest::Init(init)) = request else {
            panic!("canonical policy wire must decode as init: {request:?}");
        };
        let [objective] = init.observation_schema.objectives.as_slice() else {
            panic!("exactly one objective expected");
        };
        assert_eq!(objective.name, "throughput:avg");
        assert_eq!(objective.threshold, Some(100.0));
        assert_eq!(objective.direction, super::ObjectiveDirection::Maximize);
        let [constraint] = init.observation_schema.constraints.as_slice() else {
            panic!("exactly one constraint expected");
        };
        assert_eq!(constraint.key, "outcome:request_rate:eq:42");
        assert_eq!(constraint.operator, super::ConstraintOperator::Eq);
        assert_eq!(constraint.threshold, 42.0);
        assert_eq!(constraint.tier, None);
    }

    #[test]
    fn documented_init_and_tell_maps_decode_and_validate_exactly() {
        let init = decode_request(
            br#"{
                "protocol_version":2,
                "op":"init",
                "request_id":"opaque-rust-generated-request-id",
                "session_id":"opaque-rust-generated-id",
                "planner":"optuna",
                "planner_config":{"sampler":"tpe","n_initial_points":8,"implicit_sampler":false,"terminator":"none","plateau_window":8,"plateau_threshold":0.01,"improvement_patience":10,"objective_pooling":"mean","constraint_mode":"penalty"},
                "seed":42,
                "dimensions":[{"path":"phases.profiling.concurrency","kind":"int","lo":1,"hi":1024,"log":true}],
                "observation_schema":{
                    "objectives":[{"name":"output_token_throughput:avg","metric":"output_token_throughput","stat":"avg","direction":"maximize","threshold":null}],
                    "constraints":[{"key":"outcome:request_error_rate:le:0.01","metric":"request_error_rate","stat":"avg","operator":"le","threshold":0.01,"tier":null}]
                }
            }"#,
        )
        .expect("documented init must decode");
        let super::PlannerRequest::Init(init) = init else {
            panic!("documented init decoded as another operation")
        };

        let tell = decode_request(
            br#"{"protocol_version":2,"op":"tell","request_id":"opaque-rust-generated-request-id","session_id":"opaque-rust-generated-id","trial_id":"opaque-rust-generated-trial-id","state":"complete","objectives":{"output_token_throughput:avg":1234.5},"constraint_violations":{"outcome:request_error_rate:le:0.01":-0.005},"trial_constraint_violations":[{"outcome:request_error_rate:le:0.01":-0.005}]}"#,
        )
        .expect("documented tell must decode");
        let super::PlannerRequest::Tell(tell) = tell else {
            panic!("documented tell decoded as another operation")
        };
        super::validate_observations(
            &init.observation_schema,
            &tell.state,
            tell.objectives.as_ref(),
            tell.constraint_violations.as_ref(),
        )
        .expect("documented tell must match documented init schema");
        super::validate_trial_constraints(
            &init.observation_schema,
            &tell.state,
            tell.trial_constraint_violations.as_deref(),
        )
        .expect("documented per-trial maps must match documented init schema");
    }

    #[test]
    fn oversized_request_is_rejected_before_json_decoding() {
        let mut request = br#"{"protocol_version":2,"op":"init","request_id":"request-1","session_id":"session-1"}"#.to_vec();
        request.resize(super::MAX_FRAME_BYTES + 1, b' ');

        assert!(matches!(
            decode_request(&request),
            Err(super::ProtocolError::FrameTooLarge { .. })
        ));
    }

    #[test]
    fn ready_response_is_closed_bounded_and_identity_bearing() {
        let response = super::decode_response(
            br#"{
                "protocol_version":2,
                "op":"ready",
                "request_id":"request-1",
                "session_id":"session-1",
                "build_identity":"planner-shim-2026.09.14",
                "dependencies":{"optuna":"4.7.0","scipy":"1.16.1"}
            }"#,
        );

        let Ok(PlannerResponse::Ready(ready)) = response else {
            panic!("complete ready response must decode as ready: {response:?}");
        };
        assert_eq!(ready.build_identity, "planner-shim-2026.09.14");
        assert_eq!(
            ready.dependencies,
            BTreeMap::from([
                ("optuna".to_owned(), "4.7.0".to_owned()),
                ("scipy".to_owned(), "1.16.1".to_owned()),
            ])
        );

        let unknown_field = super::decode_response(
            br#"{"protocol_version":2,"op":"ready","request_id":"request-1","session_id":"session-1","build_identity":"planner-shim-2026.09.14","dependencies":{},"extra":1}"#,
        );
        assert!(
            unknown_field.is_err(),
            "ready response is closed: {unknown_field:?}"
        );
    }

    #[test]
    fn ask_and_suggestion_exchange_carry_only_rust_allocated_identities() {
        let ask = decode_request(
            br#"{"protocol_version":2,"op":"ask","request_id":"request-2","session_id":"session-1","trial_id":"trial-1"}"#,
        );
        let suggestion = super::decode_response(
            br#"{"protocol_version":2,"op":"suggestion","request_id":"request-2","session_id":"session-1","trial_id":"trial-1","parameters":{"phases.profiling.concurrency":64}}"#,
        );

        assert!(ask.is_ok(), "ask must decode: {ask:?}");
        assert!(suggestion.is_ok(), "suggestion must decode: {suggestion:?}");
    }

    #[test]
    fn tell_and_terminal_responses_have_closed_outcome_shapes() {
        let tell = decode_request(
            br#"{"protocol_version":2,"op":"tell","request_id":"request-3","session_id":"session-1","trial_id":"trial-1","state":"complete","objectives":{"throughput":1234.5},"constraint_violations":{"ttft_p95_ms":-62.2},"trial_constraint_violations":[{"ttft_p95_ms":-62.2}]}"#,
        );
        let acknowledged = super::decode_response(
            br#"{"protocol_version":2,"op":"acknowledged","request_id":"request-3","session_id":"session-1","trial_id":"trial-1"}"#,
        );
        let complete = super::decode_response(
            br#"{"protocol_version":2,"op":"search_complete","request_id":"request-4","session_id":"session-1","reason":"algorithm_converged"}"#,
        );

        assert!(tell.is_ok(), "tell must decode: {tell:?}");
        assert!(
            acknowledged.is_ok(),
            "acknowledgement must decode: {acknowledged:?}"
        );
        assert!(
            complete.is_ok(),
            "terminal response must decode: {complete:?}"
        );
    }

    #[test]
    fn smooth_terminal_response_carries_optional_boundary_facts() {
        let complete = super::decode_response(
            br#"{"protocol_version":2,"op":"search_complete","request_id":"request-4","session_id":"session-1","reason":"smooth_isotonic_precision_reached","boundary_type":"cliff","binding_constraint":"time_to_first_token:p95","boundary_ci":{"lo":-10.0,"hi":-8.0}}"#,
        )
        .expect("smooth terminal response must decode");
        match complete {
            super::PlannerResponse::SearchComplete(complete) => {
                assert_eq!(complete.boundary_type.as_deref(), Some("cliff"));
                assert_eq!(
                    complete.binding_constraint.as_deref(),
                    Some("time_to_first_token:p95")
                );
                let ci = complete.boundary_ci.expect("replicate CI");
                assert_eq!((ci.lo, ci.hi), (-10.0, -8.0));
            }
            other => panic!("expected search_complete, got {other:?}"),
        }
    }

    #[test]
    fn complete_observations_must_match_every_initialized_key() {
        let schema = super::ObservationSchema {
            objectives: vec![super::Objective {
                name: "request_latency:p95".into(),
                metric: "request_latency".into(),
                stat: super::ObservationStat::P95,
                direction: super::ObjectiveDirection::Minimize,
                threshold: None,
            }],
            constraints: vec![super::Constraint {
                key: "sla:time_to_first_token:p95:lt:200".into(),
                metric: "time_to_first_token".into(),
                stat: super::ObservationStat::P95,
                operator: super::ConstraintOperator::Lt,
                threshold: 200.0,
                tier: None,
            }],
        };
        let objectives = std::collections::BTreeMap::from([("request_latency:p95".into(), 100.0)]);
        let constraints = std::collections::BTreeMap::from([(
            "sla:time_to_first_token:p95:lt:200".into(),
            Some(-20.0),
        )]);

        assert!(
            super::validate_observations(
                &schema,
                &super::SearchCandidateState::Complete,
                Some(&objectives),
                Some(&constraints),
            )
            .is_ok()
        );
        assert!(
            super::validate_observations(
                &schema,
                &super::SearchCandidateState::Complete,
                Some(&objectives),
                Some(&std::collections::BTreeMap::new()),
            )
            .is_err()
        );
    }

    #[test]
    fn helper_policy_error_is_a_valid_correlated_response() {
        let response = super::decode_response(
            br#"{"protocol_version":2,"op":"error","request_id":"request-2","session_id":"session-1","code":"unsupported_sampler","message":"botorch is unavailable"}"#,
        );

        assert!(response.is_ok(), "helper error must decode: {response:?}");
    }

    #[test]
    fn recovery_and_shutdown_operations_are_part_of_v2() {
        for request in [
            br#"{"protocol_version":2,"op":"restore_begin","request_id":"request-5","session_id":"session-1"}"# as &[u8],
            br#"{"protocol_version":2,"op":"restore_trial","request_id":"request-6","session_id":"session-1","trial_id":"trial-1","state":"complete","parameters":{"phases.profiling.concurrency":64},"objectives":{"throughput":1.0},"constraint_violations":{},"trial_constraint_violations":[{}]}"#,
            br#"{"protocol_version":2,"op":"restore_complete","request_id":"request-7","session_id":"session-1"}"#,
            br#"{"protocol_version":2,"op":"shutdown","request_id":"request-8","session_id":"session-1"}"#,
        ] {
            assert!(decode_request(request).is_ok(), "v2 request must decode");
        }
    }

    #[test]
    fn restore_complete_returns_a_deterministic_history_digest() {
        let response = super::decode_response(
            br#"{"protocol_version":2,"op":"restore_complete","request_id":"request-7","session_id":"session-1","history_digest":"blake3:abc"}"#,
        );
        let Ok(PlannerResponse::RestoreComplete(complete)) = response else {
            panic!("restore_complete must decode: {response:?}");
        };
        assert_eq!(complete.history_digest, "blake3:abc");
        assert_eq!(complete.request_id, "request-7");
    }

    #[test]
    fn terminal_outcome_shape_depends_on_state() {
        let incomplete_complete = decode_request(
            br#"{"protocol_version":2,"op":"tell","request_id":"request-9","session_id":"session-1","trial_id":"trial-1","state":"complete"}"#,
        );
        let populated_failure = decode_request(
            br#"{"protocol_version":2,"op":"tell","request_id":"request-10","session_id":"session-1","trial_id":"trial-1","state":"failed","objectives":{},"constraint_violations":{}}"#,
        );
        // The pooled maps alone are not a complete outcome: the cell
        // verdict needs the per-trial maps, and a failure carries none.
        let missing_trials = decode_request(
            br#"{"protocol_version":2,"op":"tell","request_id":"request-11","session_id":"session-1","trial_id":"trial-1","state":"complete","objectives":{"throughput":1.0},"constraint_violations":{}}"#,
        );
        let empty_trials = decode_request(
            br#"{"protocol_version":2,"op":"tell","request_id":"request-12","session_id":"session-1","trial_id":"trial-1","state":"complete","objectives":{"throughput":1.0},"constraint_violations":{},"trial_constraint_violations":[]}"#,
        );
        let failure_with_trials = decode_request(
            br#"{"protocol_version":2,"op":"tell","request_id":"request-13","session_id":"session-1","trial_id":"trial-1","state":"failed","objectives":null,"constraint_violations":null,"trial_constraint_violations":[{}]}"#,
        );

        assert!(incomplete_complete.is_err());
        assert!(populated_failure.is_err());
        assert!(missing_trials.is_err());
        assert!(empty_trials.is_err());
        assert!(failure_with_trials.is_err());
    }

    /// An unconstrained search has no constraint keys: each trial's map is
    /// legitimately empty, and a complete outcome still needs one map per trial.
    #[test]
    fn unconstrained_search_accepts_empty_per_trial_maps() {
        let schema = super::ObservationSchema {
            objectives: Vec::new(),
            constraints: Vec::new(),
        };
        let complete = super::SearchCandidateState::Complete;
        let two_trials = vec![
            std::collections::BTreeMap::new(),
            std::collections::BTreeMap::new(),
        ];
        assert!(super::validate_trial_constraints(&schema, &complete, Some(&two_trials)).is_ok());
        assert!(super::validate_trial_constraints(&schema, &complete, Some(&[])).is_err());
        assert!(super::validate_trial_constraints(&schema, &complete, None).is_err());
    }

    #[test]
    fn per_trial_maps_must_match_every_initialized_constraint() {
        let schema = super::ObservationSchema {
            objectives: Vec::new(),
            constraints: vec![super::Constraint {
                key: "sla:time_to_first_token:p95:lt:200".into(),
                metric: "time_to_first_token".into(),
                stat: super::ObservationStat::P95,
                operator: super::ConstraintOperator::Lt,
                threshold: 200.0,
                tier: None,
            }],
        };
        let complete = super::SearchCandidateState::Complete;
        let exact = vec![std::collections::BTreeMap::from([(
            "sla:time_to_first_token:p95:lt:200".to_owned(),
            Some(-1.0),
        )])];
        assert!(super::validate_trial_constraints(&schema, &complete, Some(&exact)).is_ok());
        let extra = vec![std::collections::BTreeMap::from([
            ("sla:time_to_first_token:p95:lt:200".to_owned(), Some(-1.0)),
            ("unknown".to_owned(), None),
        ])];
        assert!(super::validate_trial_constraints(&schema, &complete, Some(&extra)).is_err());
        let missing = vec![std::collections::BTreeMap::new()];
        assert!(super::validate_trial_constraints(&schema, &complete, Some(&missing)).is_err());
        assert!(super::validate_trial_constraints(&schema, &complete, None).is_err());

        // Without constraints a complete trial still reports its (empty) map:
        // `[{}]`, never an absent or empty array.
        let unconstrained = super::ObservationSchema {
            objectives: Vec::new(),
            constraints: Vec::new(),
        };
        let one_empty = vec![std::collections::BTreeMap::new()];
        assert!(
            super::validate_trial_constraints(&unconstrained, &complete, Some(&one_empty)).is_ok()
        );
        assert!(super::validate_trial_constraints(&unconstrained, &complete, None).is_err());
        assert!(super::validate_trial_constraints(&unconstrained, &complete, Some(&[])).is_err());
    }
}
