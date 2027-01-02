// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Data models for the operator's progress client.
//!
//! The port of the Python AIPerf operator's progress models plus the three
//! vocabulary types that module imports (`SystemState` and `CreditPhase` from
//! `aiperf.common.enums`, `PhaseKind` from `aiperf.common.types`) and the
//! `CombinedPhaseStats` wire model. Retry tunables live on
//! `crate::operator::config::ProgressSettings`; only
//! [`RETRYABLE_STATUS_CODES`] — a fixed HTTP-status set, not a tunable — stays
//! here, exactly as in Python.
//!
//! The `phases` map preserves wire insertion order with an [`IndexMap`] so
//! the "latest phase by `start_ns`" lookups resolve ties the way Python's
//! insertion-ordered `dict` + `max` do (first maximal element wins).

use std::fmt;

use aiperf_core::model::exchange::credit::CreditPhase;
use indexmap::IndexMap;
use serde::{Deserialize, Deserializer, Serialize};

/// HTTP status codes that are retryable (transient failures). Not a tunable —
/// these are the canonical RFC-7231/7232 transient codes; do not promote to
/// env.
pub const RETRYABLE_STATUS_CODES: [u16; 6] = [408, 429, 500, 502, 503, 504];

/// Whether `status` is one of the retryable transient HTTP statuses.
#[must_use]
pub fn is_retryable_status(status: u16) -> bool {
    RETRYABLE_STATUS_CODES.contains(&status)
}

/// State of the system as a whole, mirrored from the controller's
/// `/api/progress` payload.
///
/// The port of `aiperf.common.enums.SystemState`
/// (the oracle's enum). Parsing follows
/// `CaseInsensitiveStrEnum`: lowercase and dash-to-underscore normalization,
/// so `"PROFILING"` and `"Processing"` both parse. Unknown values do not
/// parse; the client substitutes [`SystemState::Initializing`] for them so a
/// mixed-version controller never breaks the operator's progress loop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SystemState {
    /// The system is initializing. This is the initial state.
    #[default]
    Initializing,
    /// The system is configuring services.
    Configuring,
    /// The system is ready to start profiling. A temporary state that should
    /// be followed by [`SystemState::Profiling`].
    Ready,
    /// The system is running a profiling run.
    Profiling,
    /// The system is processing results.
    Processing,
    /// The system is stopping.
    Stopping,
    /// The system is shutting down. This is the final state.
    Shutdown,
}

impl SystemState {
    /// Parse a wire value with `CaseInsensitiveStrEnum` semantics: case and
    /// dash/underscore differences are normalized away.
    #[must_use]
    pub fn from_wire(value: &str) -> Option<Self> {
        let normalized = value.to_lowercase().replace('-', "_");
        match normalized.as_str() {
            "initializing" => Some(Self::Initializing),
            "configuring" => Some(Self::Configuring),
            "ready" => Some(Self::Ready),
            "profiling" => Some(Self::Profiling),
            "processing" => Some(Self::Processing),
            "stopping" => Some(Self::Stopping),
            "shutdown" => Some(Self::Shutdown),
            _ => None,
        }
    }

    /// The canonical wire spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Initializing => "initializing",
            Self::Configuring => "configuring",
            Self::Ready => "ready",
            Self::Profiling => "profiling",
            Self::Processing => "processing",
            Self::Stopping => "stopping",
            Self::Shutdown => "shutdown",
        }
    }

    /// Position in the forward-only lifecycle, for monotonicity checks.
    ///
    /// Consumers (`AIPerfJob.status.subPhase`, dashboards) treat this as a
    /// forward-only sequence, so a late message from a cancelled component
    /// must not walk it backwards.
    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::Initializing => 0,
            Self::Configuring => 1,
            Self::Ready => 2,
            Self::Profiling => 3,
            Self::Processing => 4,
            Self::Stopping => 5,
            Self::Shutdown => 6,
        }
    }
}

impl fmt::Display for SystemState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The phase semantic kind: the `Literal["warmup", "profiling"]` of
/// `aiperf.common.types.PhaseKind`.
///
/// Unlike [`CreditPhase`] (a `CaseInsensitiveStrEnum`), the Python `Literal`
/// is exact-match, so deserialization here is deliberately strict: a
/// mixed-case `phase_kind` is a malformed payload, and the operator skips the
/// offending phase entry rather than guessing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhaseKind {
    /// Warmup traffic (not measured).
    Warmup,
    /// The measured, results-producing phase.
    Profiling,
}

impl PhaseKind {
    /// The canonical wire spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Warmup => "warmup",
            Self::Profiling => "profiling",
        }
    }
}

impl fmt::Display for PhaseKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Convert seconds to nanoseconds for the injected clock, saturating at the
/// representable range.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(crate) fn seconds_to_ns(seconds: f64) -> i64 {
    (seconds * 1e9).clamp(0.0, i64::MAX as f64) as i64
}

/// The canonical wire spelling of a [`CreditPhase`]
/// (`str(CreditPhase.WARMUP)` == `"warmup"` under `CaseInsensitiveStrEnum`).
#[must_use]
pub const fn credit_phase_str(phase: CreditPhase) -> &'static str {
    match phase {
        CreditPhase::Warmup => "warmup",
        CreditPhase::Profiling => "profiling",
    }
}

/// Deserialize a [`CreditPhase`] with `CaseInsensitiveStrEnum` semantics:
/// case and dash/underscore differences are normalized away
/// (the oracle's `_missing_`).
fn deserialize_credit_phase<'de, D>(deserializer: D) -> Result<CreditPhase, D::Error>
where
    D: Deserializer<'de>,
{
    let value = String::deserialize(deserializer)?;
    let normalized = value.to_lowercase().replace('-', "_");
    match normalized.as_str() {
        "warmup" => Ok(CreditPhase::Warmup),
        "profiling" => Ok(CreditPhase::Profiling),
        _ => Err(serde::de::Error::custom(format!(
            "unknown credit phase {value:?}"
        ))),
    }
}

/// Reject a value that violates its Pydantic bound, so a malformed phase
/// entry is skipped exactly as a `ValidationError` skips it in Python.
fn require_ge0(name: &str, value: Option<i64>) -> Result<Option<i64>, String> {
    match value {
        Some(v) if v < 0 => Err(format!("{name}: input should be >= 0")),
        other => Ok(other),
    }
}

/// `gt=0` bound (`total_expected_requests`, `expected_num_sessions`).
fn require_gt0(name: &str, value: Option<i64>) -> Result<Option<i64>, String> {
    match value {
        Some(v) if v <= 0 => Err(format!("{name}: input should be > 0")),
        other => Ok(other),
    }
}

/// `ge=0` bound on an optional float.
fn require_ge0_f(name: &str, value: Option<f64>) -> Result<Option<f64>, String> {
    match value {
        // Pydantic's `ge=0` rejects NaN (the comparison is false) too.
        Some(v) if v < 0.0 || v.is_nan() => Err(format!("{name}: input should be >= 0")),
        other => Ok(other),
    }
}

/// `gt=0` bound on an optional float (`expected_duration_sec`).
fn require_gt0_f(name: &str, value: Option<f64>) -> Result<Option<f64>, String> {
    match value {
        Some(v) if v <= 0.0 || v.is_nan() => Err(format!("{name}: input should be > 0")),
        other => Ok(other),
    }
}

/// Nanoseconds per second, for the elapsed-time helpers.
const NANOS_PER_SECOND: f64 = 1_000_000_000.0;

/// Pydantic lax-mode coercions for the wire fields.
///
/// The Python models are non-strict Pydantic: `"20"` parses as 20, `30.0` as
/// 30 (integral floats only), `true` as 1, and booleans accept the
/// `true/1/yes/on/y/t` + `false/0/no/off/n/f` string sets. The controller
/// emits canonical types, so this matters only for mixed-version or partial
/// peers — but a rejected coercion skips the whole phase entry, and a skipped
/// profiling phase makes a completed job look incomplete.
mod lax {
    use serde::{Deserialize, Deserializer};
    use serde_json::Value;

    /// Python's `int(str)`: surrounding whitespace, an optional sign, and
    /// single underscores between digits; no decimal point.
    fn parse_python_int(text: &str) -> Option<i64> {
        let text = text.trim();
        if text.is_empty() {
            return None;
        }
        let bytes = text.as_bytes();
        let digits = match bytes.first() {
            Some(b'+' | b'-') => &text[1..],
            _ => text,
        };
        if digits.is_empty()
            || digits.starts_with('_')
            || digits.ends_with('_')
            || digits.contains("__")
            || !digits.bytes().all(|b| b.is_ascii_digit() || b == b'_')
        {
            return None;
        }
        let cleaned: String = text.chars().filter(|c| *c != '_').collect();
        cleaned.parse().ok()
    }

    /// Python's `float(str)`: whitespace, signs, underscores between digits,
    /// and the `inf`/`infinity`/`nan` words (Rust's `f64::from_str` accepts
    /// the same words case-insensitively).
    fn parse_python_float(text: &str) -> Option<f64> {
        let text = text.trim();
        if text.is_empty() {
            return None;
        }
        let has_underscores = text.contains('_');
        let cleaned;
        let candidate = if has_underscores {
            cleaned = text.replace('_', "");
            &cleaned
        } else {
            text
        };
        candidate.parse().ok()
    }

    fn to_i64(value: &Value) -> Option<i64> {
        match value {
            Value::Bool(flag) => Some(i64::from(*flag)),
            Value::Number(number) => {
                if let Some(int) = number.as_i64() {
                    return Some(int);
                }
                let float = number.as_f64()?;
                if float.fract() == 0.0 && float.is_finite() {
                    #[allow(clippy::cast_possible_truncation)]
                    return Some(float as i64);
                }
                None
            }
            Value::String(text) => parse_python_int(text),
            _ => None,
        }
    }

    fn to_f64(value: &Value) -> Option<f64> {
        match value {
            Value::Bool(flag) => Some(if *flag { 1.0 } else { 0.0 }),
            Value::Number(number) => number.as_f64(),
            Value::String(text) => parse_python_float(text),
            _ => None,
        }
    }

    fn to_bool(value: &Value) -> Option<bool> {
        match value {
            Value::Bool(flag) => Some(*flag),
            Value::Number(number) => match number.as_i64()? {
                0 => Some(false),
                1 => Some(true),
                _ => None,
            },
            Value::String(text) => match text.trim().to_lowercase().as_str() {
                "t" | "true" | "y" | "yes" | "on" | "1" => Some(true),
                "f" | "false" | "n" | "no" | "off" | "0" => Some(false),
                _ => None,
            },
            _ => None,
        }
    }

    pub(super) fn i64v<'de, D>(deserializer: D) -> Result<i64, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = Value::deserialize(deserializer)?;
        to_i64(&value).ok_or_else(|| serde::de::Error::custom("expected an integer"))
    }

    pub(super) fn opt_i64<'de, D>(deserializer: D) -> Result<Option<i64>, D::Error>
    where
        D: Deserializer<'de>,
    {
        match Option::<Value>::deserialize(deserializer)? {
            None | Some(Value::Null) => Ok(None),
            Some(value) => to_i64(&value)
                .map(Some)
                .ok_or_else(|| serde::de::Error::custom("expected an integer")),
        }
    }

    pub(super) fn opt_f64<'de, D>(deserializer: D) -> Result<Option<f64>, D::Error>
    where
        D: Deserializer<'de>,
    {
        match Option::<Value>::deserialize(deserializer)? {
            None | Some(Value::Null) => Ok(None),
            Some(value) => to_f64(&value)
                .map(Some)
                .ok_or_else(|| serde::de::Error::custom("expected a number")),
        }
    }

    pub(super) fn boolv<'de, D>(deserializer: D) -> Result<bool, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = Value::deserialize(deserializer)?;
        to_bool(&value).ok_or_else(|| serde::de::Error::custom("expected a boolean"))
    }
}

/// Combined request and record progress for one benchmark phase, as the
/// controller reports it on `/api/progress`.
///
/// The port of `CombinedPhaseStats` (`BasePhaseStats` + `CreditPhaseStats` +
/// `PhaseRecordsStats`).
/// Unknown keys are ignored on deserialize: the Python client pre-filters
/// each phase entry to the declared model fields before construction,
/// which is the same observable behavior.
///
/// Numeric bounds (`ge=0`, `gt=0`) are Pydantic validation constraints, not
/// decoration: an entry that violates them is rejected by
/// [`CombinedPhaseStats::validate`], and the client skips that phase with a
/// warning, exactly like the Python `except (ValueError, TypeError,
/// AttributeError)` path.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CombinedPhaseStats {
    /// The type of credit phase, such as warmup or profiling. Required.
    #[serde(deserialize_with = "deserialize_credit_phase")]
    phase: CreditPhase,
    /// Absolute index in the ordered phases list.
    #[serde(
        default,
        deserialize_with = "lax::opt_i64",
        skip_serializing_if = "Option::is_none"
    )]
    pub phase_index: Option<i64>,
    /// Index among profiling-kind phases; `None` for warmup.
    #[serde(
        default,
        deserialize_with = "lax::opt_i64",
        skip_serializing_if = "Option::is_none"
    )]
    pub profiling_index: Option<i64>,
    /// User-provided unique phase name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_name: Option<String>,
    /// Phase semantic kind: warmup or profiling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_kind: Option<PhaseKind>,
    /// The start time of the credit phase in nanoseconds.
    #[serde(
        default,
        deserialize_with = "lax::opt_i64",
        skip_serializing_if = "Option::is_none"
    )]
    pub start_ns: Option<i64>,
    /// The time of the last sent credit in nanoseconds. `None` while the
    /// phase has not sent all credits.
    #[serde(
        default,
        deserialize_with = "lax::opt_i64",
        skip_serializing_if = "Option::is_none"
    )]
    pub sent_end_ns: Option<i64>,
    /// The time the last credit returned from the workers, in nanoseconds.
    /// `None` while the phase has not completed.
    #[serde(
        default,
        deserialize_with = "lax::opt_i64",
        skip_serializing_if = "Option::is_none"
    )]
    pub requests_end_ns: Option<i64>,
    /// The timestamp after the phase START baseline request was published,
    /// when available.
    #[serde(
        default,
        deserialize_with = "lax::opt_i64",
        skip_serializing_if = "Option::is_none"
    )]
    pub baseline_start_ns: Option<i64>,
    /// The timestamp after the phase END baseline request was published, when
    /// available.
    #[serde(
        default,
        deserialize_with = "lax::opt_i64",
        skip_serializing_if = "Option::is_none"
    )]
    pub baseline_end_ns: Option<i64>,
    /// The total number of expected requests. `None` when the phase is not
    /// request-count based.
    #[serde(
        default,
        deserialize_with = "lax::opt_i64",
        skip_serializing_if = "Option::is_none"
    )]
    pub total_expected_requests: Option<i64>,
    /// The expected duration of the credit phase in seconds. `None` when the
    /// phase is not time based.
    #[serde(
        default,
        deserialize_with = "lax::opt_f64",
        skip_serializing_if = "Option::is_none"
    )]
    pub expected_duration_sec: Option<f64>,
    /// The expected number of user sessions. `None` when the phase is not
    /// session-count based.
    #[serde(
        default,
        deserialize_with = "lax::opt_i64",
        skip_serializing_if = "Option::is_none"
    )]
    pub expected_num_sessions: Option<i64>,
    /// The expected grace period duration in seconds. `None` when there is no
    /// grace period limit.
    #[serde(
        default,
        deserialize_with = "lax::opt_f64",
        skip_serializing_if = "Option::is_none"
    )]
    pub expected_grace_period_sec: Option<f64>,
    /// The final number of requests sent. `None` while incomplete.
    #[serde(
        default,
        deserialize_with = "lax::opt_i64",
        skip_serializing_if = "Option::is_none"
    )]
    pub final_requests_sent: Option<i64>,
    /// The final number of requests completed (success OR error, but NOT
    /// cancelled). `None` while incomplete.
    #[serde(
        default,
        deserialize_with = "lax::opt_i64",
        skip_serializing_if = "Option::is_none"
    )]
    pub final_requests_completed: Option<i64>,
    /// The final number of requests cancelled. `None` while incomplete.
    #[serde(
        default,
        deserialize_with = "lax::opt_i64",
        skip_serializing_if = "Option::is_none"
    )]
    pub final_requests_cancelled: Option<i64>,
    /// The final number of requests that returned errors. `None` while
    /// incomplete.
    #[serde(
        default,
        deserialize_with = "lax::opt_i64",
        skip_serializing_if = "Option::is_none"
    )]
    pub final_request_errors: Option<i64>,
    /// The final number of unique user sessions sent. `None` while
    /// incomplete.
    #[serde(
        default,
        deserialize_with = "lax::opt_i64",
        skip_serializing_if = "Option::is_none"
    )]
    pub final_sent_sessions: Option<i64>,
    /// The final number of unique user sessions completed. `None` while
    /// incomplete.
    #[serde(
        default,
        deserialize_with = "lax::opt_i64",
        skip_serializing_if = "Option::is_none"
    )]
    pub final_completed_sessions: Option<i64>,
    /// The final number of unique user sessions cancelled (final turn
    /// cancelled). `None` while incomplete.
    #[serde(
        default,
        deserialize_with = "lax::opt_i64",
        skip_serializing_if = "Option::is_none"
    )]
    pub final_cancelled_sessions: Option<i64>,
    /// Whether the phase timed out (only valid for time-based phases that
    /// have finished sending credits).
    #[serde(default, deserialize_with = "lax::boolv")]
    pub timeout_triggered: bool,
    /// Whether the phase timed out within the grace period.
    #[serde(default, deserialize_with = "lax::boolv")]
    pub grace_period_timeout_triggered: bool,
    /// Whether the credit phase was cancelled.
    #[serde(default, deserialize_with = "lax::boolv")]
    pub was_cancelled: bool,
    /// The number of requests sent to the workers so far.
    #[serde(default, deserialize_with = "lax::i64v")]
    pub requests_sent: i64,
    /// The number of requests completed by the workers so far.
    #[serde(default, deserialize_with = "lax::i64v")]
    pub requests_completed: i64,
    /// The number of requests cancelled by the workers so far.
    #[serde(default, deserialize_with = "lax::i64v")]
    pub requests_cancelled: i64,
    /// The number of requests that returned errors from the workers so far.
    #[serde(default, deserialize_with = "lax::i64v")]
    pub request_errors: i64,
    /// The number of unique user sessions that have been sent so far.
    #[serde(default, deserialize_with = "lax::i64v")]
    pub sent_sessions: i64,
    /// The number of unique user sessions that have been completed so far.
    #[serde(default, deserialize_with = "lax::i64v")]
    pub completed_sessions: i64,
    /// The number of unique user sessions that have been cancelled so far.
    #[serde(default, deserialize_with = "lax::i64v")]
    pub cancelled_sessions: i64,
    /// The total number of turns in all user sessions so far (not all have
    /// been sent or returned yet).
    #[serde(default, deserialize_with = "lax::i64v")]
    pub total_session_turns: i64,
    /// The time at which the phase completed processing all records
    /// (nanoseconds).
    #[serde(
        default,
        deserialize_with = "lax::opt_i64",
        skip_serializing_if = "Option::is_none"
    )]
    pub records_end_ns: Option<i64>,
    /// The number of records processed successfully.
    #[serde(default, deserialize_with = "lax::i64v")]
    pub success_records: i64,
    /// The number of records processed with errors.
    #[serde(default, deserialize_with = "lax::i64v")]
    pub error_records: i64,
    /// Request throughput.
    #[serde(
        default,
        deserialize_with = "lax::opt_f64",
        skip_serializing_if = "Option::is_none"
    )]
    pub requests_per_second: Option<f64>,
    /// Record processing throughput.
    #[serde(
        default,
        deserialize_with = "lax::opt_f64",
        skip_serializing_if = "Option::is_none"
    )]
    pub records_per_second: Option<f64>,
    /// Remaining request time estimate.
    #[serde(
        default,
        deserialize_with = "lax::opt_f64",
        skip_serializing_if = "Option::is_none"
    )]
    pub requests_eta_sec: Option<f64>,
    /// Remaining record time estimate.
    #[serde(
        default,
        deserialize_with = "lax::opt_f64",
        skip_serializing_if = "Option::is_none"
    )]
    pub records_eta_sec: Option<f64>,
    /// The last time this stats payload was refreshed (nanoseconds).
    #[serde(
        default,
        deserialize_with = "lax::opt_i64",
        skip_serializing_if = "Option::is_none"
    )]
    pub last_update_ns: Option<i64>,
}

/// The phase is the one required field, so construction goes through
/// [`CombinedPhaseStats::new`]; everything else is a public field with the
/// Python default.
impl CombinedPhaseStats {
    /// Build stats for `phase` with every other field at its Python default.
    #[must_use]
    pub fn new(phase: CreditPhase) -> Self {
        Self {
            phase,
            ..Self::default()
        }
    }

    /// The credit phase of this stats entry.
    #[must_use]
    pub const fn phase(&self) -> CreditPhase {
        self.phase
    }

    /// Enforce the Pydantic numeric bounds (`ge=0` / `gt=0`).
    ///
    /// A violation means the peer sent a malformed entry; the client skips it
    /// with a warning, matching the Python per-phase `except` path.
    ///
    /// # Errors
    ///
    /// Returns a static description of the first violated bound.
    pub fn validate(&self) -> Result<(), String> {
        require_ge0("phase_index", self.phase_index)?;
        require_ge0("profiling_index", self.profiling_index)?;
        require_ge0("start_ns", self.start_ns)?;
        require_ge0("sent_end_ns", self.sent_end_ns)?;
        require_ge0("requests_end_ns", self.requests_end_ns)?;
        require_ge0("baseline_start_ns", self.baseline_start_ns)?;
        require_ge0("baseline_end_ns", self.baseline_end_ns)?;
        require_gt0("total_expected_requests", self.total_expected_requests)?;
        require_gt0_f("expected_duration_sec", self.expected_duration_sec)?;
        require_gt0("expected_num_sessions", self.expected_num_sessions)?;
        require_ge0_f("expected_grace_period_sec", self.expected_grace_period_sec)?;
        require_ge0("final_requests_sent", self.final_requests_sent)?;
        require_ge0("final_requests_completed", self.final_requests_completed)?;
        require_ge0("final_requests_cancelled", self.final_requests_cancelled)?;
        require_ge0("final_request_errors", self.final_request_errors)?;
        require_ge0("final_sent_sessions", self.final_sent_sessions)?;
        require_ge0("final_completed_sessions", self.final_completed_sessions)?;
        require_ge0("final_cancelled_sessions", self.final_cancelled_sessions)?;
        if self.requests_sent < 0 {
            return Err("requests_sent: input should be >= 0".to_owned());
        }
        if self.requests_completed < 0 {
            return Err("requests_completed: input should be >= 0".to_owned());
        }
        if self.requests_cancelled < 0 {
            return Err("requests_cancelled: input should be >= 0".to_owned());
        }
        if self.request_errors < 0 {
            return Err("request_errors: input should be >= 0".to_owned());
        }
        if self.sent_sessions < 0 {
            return Err("sent_sessions: input should be >= 0".to_owned());
        }
        if self.completed_sessions < 0 {
            return Err("completed_sessions: input should be >= 0".to_owned());
        }
        if self.cancelled_sessions < 0 {
            return Err("cancelled_sessions: input should be >= 0".to_owned());
        }
        if self.total_session_turns < 0 {
            return Err("total_session_turns: input should be >= 0".to_owned());
        }
        require_ge0("records_end_ns", self.records_end_ns)?;
        if self.success_records < 0 {
            return Err("success_records: input should be >= 0".to_owned());
        }
        if self.error_records < 0 {
            return Err("error_records: input should be >= 0".to_owned());
        }
        require_ge0_f("requests_per_second", self.requests_per_second)?;
        require_ge0_f("records_per_second", self.records_per_second)?;
        require_ge0_f("requests_eta_sec", self.requests_eta_sec)?;
        require_ge0_f("records_eta_sec", self.records_eta_sec)?;
        require_ge0("last_update_ns", self.last_update_ns)?;
        Ok(())
    }

    /// Whether this phase has warmup semantics.
    #[must_use]
    pub fn is_warmup(&self) -> bool {
        self.phase_kind == Some(PhaseKind::Warmup)
            || (self.phase_kind.is_none() && self.phase == CreditPhase::Warmup)
    }

    /// Whether this phase has profiling semantics.
    #[must_use]
    pub fn is_profiling(&self) -> bool {
        self.phase_kind == Some(PhaseKind::Profiling)
            || (self.phase_kind.is_none() && self.phase == CreditPhase::Profiling)
    }

    /// Whether the phase has started.
    #[must_use]
    pub const fn is_started(&self) -> bool {
        self.start_ns.is_some()
    }

    /// Whether all credits have been sent.
    #[must_use]
    pub const fn is_sending_complete(&self) -> bool {
        self.sent_end_ns.is_some()
    }

    /// Whether all requests have returned from the workers.
    #[must_use]
    pub const fn is_requests_complete(&self) -> bool {
        self.requests_end_ns.is_some()
    }

    /// Whether all records have been processed.
    #[must_use]
    pub const fn is_records_complete(&self) -> bool {
        self.records_end_ns.is_some()
    }

    /// Sessions started but not yet finished (no final turn returned).
    #[must_use]
    pub const fn in_flight_sessions(&self) -> i64 {
        self.sent_sessions - self.completed_sessions - self.cancelled_sessions
    }

    /// In-flight requests (sent but not completed); the current actual
    /// concurrency value for the phase.
    #[must_use]
    pub const fn in_flight_requests(&self) -> i64 {
        self.requests_sent - self.requests_completed - self.requests_cancelled
    }

    /// The total number of records processed (success + errors).
    #[must_use]
    pub const fn total_records(&self) -> i64 {
        self.success_records + self.error_records
    }

    /// The error percentage of the records processed.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn records_error_percent(&self) -> f64 {
        if self.total_records() == 0 {
            return 0.0;
        }
        (self.error_records as f64 / self.total_records() as f64) * 100.0
    }

    /// The elapsed time of the request phase, in seconds.
    ///
    /// `now_ns` stands in for Python's `time.time_ns()` so the operator's
    /// injected clock stays the only time source.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn requests_elapsed_time(&self, now_ns: i64) -> f64 {
        match (self.start_ns, self.requests_end_ns) {
            (None, _) => 0.0,
            (Some(start), Some(end)) => (end - start) as f64 / NANOS_PER_SECOND,
            (Some(start), None) => (now_ns - start) as f64 / NANOS_PER_SECOND,
        }
    }

    /// The elapsed time of the records phase, in seconds.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn records_elapsed_time(&self, now_ns: i64) -> f64 {
        match (self.start_ns, self.records_end_ns) {
            (None, _) => 0.0,
            (Some(start), Some(end)) => (end - start) as f64 / NANOS_PER_SECOND,
            (Some(start), None) => (now_ns - start) as f64 / NANOS_PER_SECOND,
        }
    }

    /// The error percentage of the requests completed.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn requests_error_percent(&self) -> f64 {
        if let Some(final_completed) = self.final_requests_completed {
            if final_completed == 0 {
                return 0.0;
            }
            // `final_request_errors` is `None` only while the phase is
            // incomplete; Python divides `None` here only when it is set.
            return (self.final_request_errors.unwrap_or(0) as f64 / final_completed as f64)
                * 100.0;
        }
        if self.requests_completed == 0 {
            return 0.0;
        }
        (self.request_errors as f64 / self.requests_completed as f64) * 100.0
    }

    /// The progress percentage of the requests completed: the most advanced
    /// stop-condition bound, capped at 100.
    ///
    /// `now_ns` stands in for Python's `time.time_ns()`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn requests_progress_percent(&self, now_ns: i64) -> Option<f64> {
        let start = self.start_ns?;
        if self.is_requests_complete() {
            return Some(100.0);
        }
        let mut percentages: Vec<f64> = Vec::new();
        if let Some(total) = self.total_expected_requests.filter(|total| *total > 0) {
            percentages.push((self.requests_completed as f64 / total as f64) * 100.0);
        }
        if let Some(duration) = self
            .expected_duration_sec
            .filter(|duration| *duration > 0.0)
        {
            let elapsed_ns = (now_ns - start) as f64;
            percentages.push(elapsed_ns / (duration * NANOS_PER_SECOND) * 100.0);
        }
        if let Some(sessions) = self.expected_num_sessions.filter(|sessions| *sessions > 0) {
            percentages.push((self.completed_sessions as f64 / sessions as f64) * 100.0);
        }
        // The highest percentage wins — the first condition met ends the
        // phase when multiple conditions exist. Capped at 100.
        percentages
            .into_iter()
            .reduce(f64::max)
            .map(|percent| percent.min(100.0))
    }
}

/// Controller-authored aggregate worker status, as seen from the operator.
///
/// Wire-format mirror of the controller's `AggregateWorkerStatus` returned by
/// the progress API. The two sides have the same shape and are intentionally
/// distinct so either can add fields without forcing a lockstep deploy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControllerAggregateWorkerStatus {
    /// Dispatch-ready worker count.
    #[serde(default, deserialize_with = "lax::i64v")]
    pub ready: i64,
    /// Declared worker count.
    #[serde(default, deserialize_with = "lax::i64v")]
    pub total: i64,
    /// Workers eligible to receive credits.
    #[serde(default, deserialize_with = "lax::i64v")]
    pub dispatchable: i64,
    /// Workers connected to the router.
    #[serde(default, deserialize_with = "lax::i64v")]
    pub router_connected: i64,
    /// Ready record processors.
    #[serde(default, deserialize_with = "lax::i64v")]
    pub ready_record_processors: i64,
    /// Declared record processors.
    #[serde(default, deserialize_with = "lax::i64v")]
    pub declared_record_processors: i64,
    /// Usable worker pods.
    #[serde(default, deserialize_with = "lax::i64v")]
    pub ready_pods: i64,
    /// Observed worker pods.
    #[serde(default, deserialize_with = "lax::i64v")]
    pub total_pods: i64,
    /// Usable but degraded worker pods.
    #[serde(default, deserialize_with = "lax::i64v")]
    pub degraded_pods: i64,
}

impl ControllerAggregateWorkerStatus {
    /// Enforce the Pydantic `ge=0` bounds on every field.
    ///
    /// # Errors
    ///
    /// Returns a static description of the first violated bound.
    pub fn validate(&self) -> Result<(), String> {
        for (name, value) in [
            ("ready", self.ready),
            ("total", self.total),
            ("dispatchable", self.dispatchable),
            ("router_connected", self.router_connected),
            ("ready_record_processors", self.ready_record_processors),
            (
                "declared_record_processors",
                self.declared_record_processors,
            ),
            ("ready_pods", self.ready_pods),
            ("total_pods", self.total_pods),
            ("degraded_pods", self.degraded_pods),
        ] {
            if value < 0 {
                return Err(format!("{name}: input should be >= 0"));
            }
        }
        Ok(())
    }
}

/// Aggregated progress across all benchmark phases.
///
/// The port of `JobProgress`: phase-specific
/// stats keyed by user-provided phase name, the controller-authored aggregate
/// worker status, and the failure/connection diagnostics. On a connection
/// failure the client returns an empty `JobProgress` with
/// [`JobProgress::connection_error`] populated rather than raising.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct JobProgress {
    /// Progress stats keyed by user-provided benchmark phase name.
    pub phases: IndexMap<String, CombinedPhaseStats>,
    /// Controller-authored aggregate worker status.
    pub workers: ControllerAggregateWorkerStatus,
    /// Whether the controller has written ALL artifacts to disk and (in K8s
    /// mode) the readiness marker. Defaults to `false` so older controllers
    /// whose progress payload omits this field appear incomplete to the
    /// operator — sub-second benchmarks otherwise let `is_requests_complete`
    /// and `is_records_complete` flip true before the exporter returns, and
    /// the operator would claim completion mid-export and fetch a partial
    /// artifact tree.
    pub results_exported: bool,
    /// Controller-side outer-lifecycle state (the configure → ready →
    /// profiling → processing → stopping flow). Distinct from the AIPerfJob
    /// top-level `phase`, which is the operator's view. The operator mirrors
    /// this to `status.subPhase`.
    pub system_state: SystemState,
    /// Error message if the job failed.
    pub error: Option<String>,
    /// Stable failed stage (a protocol-v2 `FailureStageV2` spelling) from the
    /// controller's admitted failed `run_terminal`; `None` when the controller
    /// retained no typed terminal cause.
    pub failure_stage: Option<String>,
    /// Stable machine-readable code from the controller's admitted failed
    /// `run_terminal`: the first diagnostic's code, except that a leading
    /// `distributed_run_failed` envelope yields to the first later diagnostic
    /// that carries the same message and path — the precise cause the
    /// envelope summarizes. The chosen code is served only when it is
    /// non-empty and at most 128 ASCII bytes from `[A-Za-z0-9_.:-]`; `None`
    /// when absent or unusable. The message is unaffected, because the
    /// preferred diagnostic is selected only on message and path identity.
    pub failure_code: Option<String>,
    /// Connection error if the progress API was unreachable.
    pub connection_error: Option<String>,
}

impl JobProgress {
    /// The semantic kind of a stats entry, including compatibility with
    /// older payloads that predate the explicit `phase_kind` field.
    #[must_use]
    pub fn phase_kind_of(stats: &CombinedPhaseStats) -> PhaseKind {
        if let Some(kind) = stats.phase_kind {
            return kind;
        }
        if stats.phase() == CreditPhase::Warmup {
            PhaseKind::Warmup
        } else {
            PhaseKind::Profiling
        }
    }

    /// Explicit phase identities preferred over legacy aggregate entries.
    ///
    /// A legacy controller keys its aggregate entries by the bare
    /// `CreditPhase` value (`"warmup"`/`"profiling"`) with no explicit
    /// `phase_name`; when any entry carries an explicit identity, those
    /// aggregate entries are dropped from consideration. When every entry is
    /// legacy, the full map stands.
    #[must_use]
    pub fn concrete_phases(&self) -> IndexMap<&str, &CombinedPhaseStats> {
        let concrete: IndexMap<&str, &CombinedPhaseStats> = self
            .phases
            .iter()
            .filter(|(name, stats)| {
                stats.phase_name.is_some() || name.as_str() != credit_phase_str(stats.phase())
            })
            .map(|(name, stats)| (name.as_str(), stats))
            .collect();
        if concrete.is_empty() {
            return self
                .phases
                .iter()
                .map(|(name, stats)| (name.as_str(), stats))
                .collect();
        }
        concrete
    }

    /// The name of the most recently started phase.
    ///
    /// `max` over `start_ns` with Python semantics: the first entry achieving
    /// the maximum wins ties (insertion order).
    #[must_use]
    pub fn current_phase(&self) -> Option<&str> {
        if self.phases.is_empty() {
            return None;
        }
        self.concrete_phases()
            .into_iter()
            .reduce(|best, candidate| {
                if candidate.1.start_ns.unwrap_or(0) > best.1.start_ns.unwrap_or(0) {
                    candidate
                } else {
                    best
                }
            })
            .map(|(name, _)| name)
    }

    /// Stats for [`JobProgress::current_phase`].
    #[must_use]
    pub fn current_phase_stats(&self) -> Option<&CombinedPhaseStats> {
        self.current_phase()
            .and_then(|phase| self.phases.get(phase))
    }

    /// The latest results-producing phase by semantic kind.
    #[must_use]
    pub fn primary_phase(&self) -> Option<&str> {
        self.concrete_phases()
            .into_iter()
            .filter(|(_, stats)| Self::phase_kind_of(stats) == PhaseKind::Profiling)
            .reduce(|best, candidate| {
                if candidate.1.start_ns.unwrap_or(0) > best.1.start_ns.unwrap_or(0) {
                    candidate
                } else {
                    best
                }
            })
            .map(|(name, _)| name)
    }

    /// Stats for [`JobProgress::primary_phase`].
    #[must_use]
    pub fn primary_phase_stats(&self) -> Option<&CombinedPhaseStats> {
        self.primary_phase()
            .and_then(|phase| self.phases.get(phase))
    }

    /// Whether the active phase contributes benchmark results.
    #[must_use]
    pub fn is_benchmark_phase_active(&self) -> bool {
        self.current_phase_stats()
            .is_some_and(|stats| Self::phase_kind_of(stats) == PhaseKind::Profiling)
    }

    /// Whether the job is fully complete and artifacts are fetchable.
    ///
    /// Three conditions must hold: a profiling-kind phase is present
    /// (regardless of its name), its requests AND records are complete
    /// (credits issued, records aggregated), and `results_exported` is true —
    /// the controller has flushed all exporter artifacts and the readiness
    /// marker. Without the third, the monitor races the controller's
    /// exporter on sub-second benchmarks: requests and records can complete
    /// in under a second but the export takes hundreds of milliseconds more,
    /// and the operator would otherwise claim completion mid-write.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        if !self.results_exported {
            return false;
        }
        let Some(primary) = self.primary_phase_stats() else {
            return false;
        };
        if !primary.is_requests_complete() {
            return false;
        }
        // Wait for records to finish processing too — the controller won't
        // export results until all records are received.
        primary.is_records_complete()
    }

    /// Stats for the latest profiling-kind phase.
    #[must_use]
    pub fn profiling_stats(&self) -> Option<&CombinedPhaseStats> {
        self.primary_phase_stats()
    }

    /// Stats for the latest warmup-kind phase.
    #[must_use]
    pub fn warmup_stats(&self) -> Option<&CombinedPhaseStats> {
        self.concrete_phases()
            .into_iter()
            .filter(|(_, stats)| Self::phase_kind_of(stats) == PhaseKind::Warmup)
            .map(|(_, stats)| stats)
            .reduce(|best, candidate| {
                if candidate.start_ns.unwrap_or(0) > best.start_ns.unwrap_or(0) {
                    candidate
                } else {
                    best
                }
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats(phase: CreditPhase, start_ns: Option<i64>) -> CombinedPhaseStats {
        CombinedPhaseStats {
            start_ns,
            ..CombinedPhaseStats::new(phase)
        }
    }

    #[test]
    fn system_state_parses_case_insensitively() {
        assert_eq!(
            SystemState::from_wire("profiling"),
            Some(SystemState::Profiling)
        );
        assert_eq!(
            SystemState::from_wire("PROFILING"),
            Some(SystemState::Profiling)
        );
        assert_eq!(
            SystemState::from_wire("Processing"),
            Some(SystemState::Processing)
        );
        assert_eq!(SystemState::from_wire("bogus"), None);
    }

    #[test]
    fn system_state_rank_is_the_forward_only_order() {
        assert!(SystemState::Initializing.rank() < SystemState::Ready.rank());
        assert!(SystemState::Ready.rank() < SystemState::Profiling.rank());
        assert!(SystemState::Profiling.rank() < SystemState::Processing.rank());
        assert!(SystemState::Stopping.rank() < SystemState::Shutdown.rank());
    }

    #[test]
    fn phase_kind_literal_is_exact_match() {
        // The Python `Literal["warmup", "profiling"]` rejects mixed case; a
        // phase entry carrying it is skipped as malformed.
        let parsed: Result<CombinedPhaseStats, _> =
            serde_json::from_str(r#"{"phase": "profiling", "phase_kind": "Profiling"}"#);
        assert!(parsed.is_err());
        let parsed: CombinedPhaseStats =
            serde_json::from_str(r#"{"phase": "profiling", "phase_kind": "warmup"}"#)
                .expect("lowercase literal parses");
        assert_eq!(parsed.phase_kind, Some(PhaseKind::Warmup));
    }

    #[test]
    fn credit_phase_parses_case_insensitively() {
        let parsed: CombinedPhaseStats =
            serde_json::from_str(r#"{"phase": "WARMUP"}"#).expect("case-insensitive");
        assert_eq!(parsed.phase(), CreditPhase::Warmup);
        let parsed: Result<CombinedPhaseStats, _> = serde_json::from_str(r#"{"phase": "bogus"}"#);
        assert!(parsed.is_err());
    }

    #[test]
    fn phase_is_required() {
        let parsed: Result<CombinedPhaseStats, _> = serde_json::from_str(r#"{"start_ns": 1}"#);
        assert!(parsed.is_err(), "a missing phase rejects the whole entry");
    }

    #[test]
    fn unknown_keys_are_ignored_like_the_python_prefilter() {
        let parsed: CombinedPhaseStats = serde_json::from_str(
            r#"{"phase": "profiling", "start_ns": 7, "some_future_field": 1}"#,
        )
        .expect("extra keys are dropped");
        assert_eq!(parsed.start_ns, Some(7));
        parsed.validate().expect("bounds hold");
    }

    #[test]
    fn validation_rejects_negative_counters() {
        let parsed: CombinedPhaseStats =
            serde_json::from_str(r#"{"phase": "profiling", "requests_sent": -1}"#)
                .expect("shape parses");
        assert!(parsed.validate().is_err());
    }

    #[test]
    fn validation_rejects_zero_request_expectation() {
        // `total_expected_requests` is `gt=0`, not `ge=0`.
        let parsed: CombinedPhaseStats =
            serde_json::from_str(r#"{"phase": "profiling", "total_expected_requests": 0}"#)
                .expect("shape parses");
        assert!(parsed.validate().is_err());
    }

    #[test]
    fn worker_status_validation_rejects_negative_counts() {
        let parsed: ControllerAggregateWorkerStatus =
            serde_json::from_str(r#"{"ready": -1}"#).expect("shape parses");
        assert!(parsed.validate().is_err());
        let parsed: ControllerAggregateWorkerStatus =
            serde_json::from_str(r#"{"ready": 3, "future_field": true}"#)
                .expect("unknown keys are ignored");
        parsed.validate().expect("bounds hold");
        assert_eq!(parsed.ready, 3);
    }

    #[test]
    fn current_phase_prefers_the_latest_start_with_first_max_tie_break() {
        let mut progress = JobProgress::default();
        progress
            .phases
            .insert("warmup".to_owned(), stats(CreditPhase::Warmup, Some(10)));
        progress.phases.insert(
            "profiling".to_owned(),
            stats(CreditPhase::Profiling, Some(20)),
        );
        assert_eq!(progress.current_phase(), Some("profiling"));

        // Tie: the first entry in insertion order wins, like Python's max.
        let mut tied = JobProgress::default();
        tied.phases.insert("a".to_owned(), {
            let mut s = stats(CreditPhase::Warmup, Some(5));
            s.phase_name = Some("a".to_owned());
            s
        });
        tied.phases.insert("b".to_owned(), {
            let mut s = stats(CreditPhase::Profiling, Some(5));
            s.phase_name = Some("b".to_owned());
            s
        });
        assert_eq!(tied.current_phase(), Some("a"));
    }

    #[test]
    fn concrete_phases_drop_legacy_aggregates_when_explicit_names_exist() {
        let mut progress = JobProgress::default();
        // Legacy aggregate entry: keyed by the bare phase value, no name.
        progress.phases.insert(
            "profiling".to_owned(),
            stats(CreditPhase::Profiling, Some(1)),
        );
        // Explicit identity: keyed by its user name.
        progress.phases.insert("run-0".to_owned(), {
            let mut s = stats(CreditPhase::Profiling, Some(2));
            s.phase_name = Some("run-0".to_owned());
            s
        });
        let concrete = progress.concrete_phases();
        assert!(concrete.contains_key("run-0"));
        assert!(
            !concrete.contains_key("profiling"),
            "the legacy aggregate is shadowed by the explicit identity"
        );
    }

    #[test]
    fn concrete_phases_keep_legacy_aggregates_when_nothing_is_explicit() {
        let mut progress = JobProgress::default();
        progress.phases.insert(
            "profiling".to_owned(),
            stats(CreditPhase::Profiling, Some(1)),
        );
        let concrete = progress.concrete_phases();
        assert!(concrete.contains_key("profiling"));
    }

    #[test]
    fn is_complete_requires_export_and_requests_and_records() {
        let mut progress = JobProgress::default();
        progress.phases.insert("profiling".to_owned(), {
            let mut s = stats(CreditPhase::Profiling, Some(1));
            s.requests_end_ns = Some(2);
            s.records_end_ns = Some(3);
            s
        });
        assert!(
            !progress.is_complete(),
            "results_exported=false means incomplete"
        );
        progress.results_exported = true;
        assert!(progress.is_complete());

        progress
            .phases
            .get_mut("profiling")
            .expect("phase")
            .records_end_ns = None;
        assert!(!progress.is_complete(), "records still aggregating");
        progress
            .phases
            .get_mut("profiling")
            .expect("phase")
            .records_end_ns = Some(3);
        progress
            .phases
            .get_mut("profiling")
            .expect("phase")
            .requests_end_ns = None;
        assert!(!progress.is_complete(), "requests still running");
    }

    #[test]
    fn is_complete_has_no_primary_phase_without_a_profiling_kind() {
        let mut progress = JobProgress {
            results_exported: true,
            ..JobProgress::default()
        };
        progress.phases.insert("warmup".to_owned(), {
            let mut s = stats(CreditPhase::Warmup, Some(1));
            s.requests_end_ns = Some(2);
            s.records_end_ns = Some(3);
            s
        });
        assert!(!progress.is_complete());
    }

    #[test]
    fn warmup_and_profiling_stats_select_by_semantic_kind_not_name() {
        let mut progress = JobProgress::default();
        progress.phases.insert("custom-warmup".to_owned(), {
            let mut s = stats(CreditPhase::Profiling, Some(1));
            s.phase_name = Some("custom-warmup".to_owned());
            s.phase_kind = Some(PhaseKind::Warmup);
            s
        });
        progress.phases.insert("custom-profiling".to_owned(), {
            let mut s = stats(CreditPhase::Warmup, Some(2));
            s.phase_name = Some("custom-profiling".to_owned());
            s.phase_kind = Some(PhaseKind::Profiling);
            s
        });
        assert_eq!(
            progress.primary_phase(),
            Some("custom-profiling"),
            "phase_kind wins over the credit phase"
        );
        assert_eq!(progress.warmup_stats().map(|s| s.start_ns), Some(Some(1)));
        assert!(progress.is_benchmark_phase_active());
    }

    #[test]
    fn requests_progress_percent_takes_the_most_advanced_bound_capped() {
        let mut s = stats(CreditPhase::Profiling, Some(0));
        assert_eq!(s.requests_progress_percent(1_000), None);
        s.total_expected_requests = Some(100);
        s.requests_completed = 50;
        s.expected_duration_sec = Some(10.0);
        // 50% complete, 20% time elapsed at now=2s -> 50.
        assert_eq!(s.requests_progress_percent(2_000_000_000), Some(50.0));
        s.requests_completed = 150;
        assert_eq!(s.requests_progress_percent(2_000_000_000), Some(100.0));
        s.requests_end_ns = Some(3_000_000_000);
        assert_eq!(s.requests_progress_percent(4_000_000_000), Some(100.0));
    }

    #[test]
    fn pydantic_lax_coercions_parse() {
        // `"20"` -> 20, `30.0` -> 30, `true` -> 1;
        // the completed phase must read as complete.
        let parsed: CombinedPhaseStats = serde_json::from_str(
            r#"{"phase": "profiling", "start_ns": 1, "requests_end_ns": "20",
                "records_end_ns": 30.0, "requests_completed": true,
                "total_expected_requests": "100"}"#,
        )
        .expect("lax coercions");
        parsed.validate().expect("bounds hold");
        assert_eq!(parsed.requests_end_ns, Some(20));
        assert_eq!(parsed.records_end_ns, Some(30));
        assert_eq!(parsed.requests_completed, 1);
        assert_eq!(parsed.total_expected_requests, Some(100));
        assert!(parsed.is_requests_complete());
        assert!(parsed.is_records_complete());

        // Non-integral floats and garbage strings reject the entry.
        assert!(
            serde_json::from_str::<CombinedPhaseStats>(
                r#"{"phase": "profiling", "requests_end_ns": 30.5}"#
            )
            .is_err()
        );
        assert!(
            serde_json::from_str::<CombinedPhaseStats>(
                r#"{"phase": "profiling", "requests_end_ns": "soon"}"#
            )
            .is_err()
        );
        // Booleans accept the pydantic string sets.
        let parsed: CombinedPhaseStats =
            serde_json::from_str(r#"{"phase": "profiling", "was_cancelled": "yes"}"#)
                .expect("string bool");
        assert!(parsed.was_cancelled);
    }

    #[test]
    fn error_percentages_follow_the_python_zero_guards() {
        let mut s = stats(CreditPhase::Profiling, Some(0));
        assert_eq!(s.requests_error_percent(), 0.0);
        s.requests_completed = 4;
        s.request_errors = 1;
        assert_eq!(s.requests_error_percent(), 25.0);
        s.final_requests_completed = Some(10);
        s.final_request_errors = Some(1);
        assert_eq!(s.requests_error_percent(), 10.0);
        assert_eq!(s.records_error_percent(), 0.0);
        s.success_records = 3;
        s.error_records = 1;
        assert_eq!(s.records_error_percent(), 25.0);
    }
}
