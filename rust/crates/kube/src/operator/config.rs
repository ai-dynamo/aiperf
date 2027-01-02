// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed environment configuration for the in-cluster AIPerf operator.
//!
//! Every setting the operator reads from its environment lives here, with the
//! accepted variable name, default, and bound. The nested groups each carry
//! their own prefix rather than deriving it from the root, so a group's
//! variables are read independently of the root prefix.
//!
//! Unknown variables are ignored: the Python AIPerf root settings object is
//! declared `extra="allow"`, so a variable this build does not know must not
//! fail startup.
//!
//! The pydantic-compatible integer grammar is owned by
//! `aiperf_core::env::parse_python_int`;
//! the float and boolean grammars are `aiperf_core::env::parse_oracle_float` and
//! `aiperf_core::env::python_bool_spelling`, shared with every `AIPERF_*` tunable. They
//! are the single owner for every in-cluster Rust reader of these variables: the
//! operator process itself, the operator HTTP surfaces in
//! `operator::http`, and the results-server/dashboard roles in
//! `aiperf`. A pod reads one variable through one grammar; the Python
//! AIPerf oracle parses every one of them with pydantic-settings, so any
//! second grammar is a live divergence from the accepted contract.
//!
//! Unlike the Python AIPerf root `_OperatorEnvironment`, this module does not
//! load a working-directory `.env` file. That difference concerns root fields
//! only; the nested Python groups also read the process environment
//! exclusively.
//! OS environment enumeration never assumes Unicode: unrepresentable names and
//! unrelated values are ignored; any non-Unicode `AIPERF_*` value is a redacted
//! configuration error, including unknown prefixed keys. This deliberately
//! rejects ambiguous configuration rather than lossily rewriting credentials
//! or paths. Python instead preserves such bytes via surrogateescape.

use std::collections::BTreeMap;
use std::path::PathBuf;

use aiperf_core::kubernetes_contracts::vocabulary::{DEFAULT_OPERATOR_NAMESPACE, is_dns_label};
use serde::Deserialize;
use thiserror::Error;

/// A configuration value was present but outside its accepted domain.
///
/// The message never reflects the offending value: several of these settings
/// are credential-adjacent (the mutating-route token) and an operator's startup
/// diagnostics are not a safe place to echo environment contents.
#[derive(Debug, Error)]
pub enum ConfigError {
    /// An AIPERF-prefixed OS value cannot be represented by the typed config.
    #[error("operator environment contains a non-Unicode AIPERF setting value")]
    NonUnicodeEnvironment,
    /// A value was present but could not be parsed as the declared type.
    #[error("operator setting `{name}` is not a valid {expected}")]
    InvalidType {
        /// The environment variable name.
        name: &'static str,
        /// The expected type spelling.
        expected: &'static str,
    },
    /// A value parsed but fell outside its accepted range.
    #[error("operator setting `{name}` is out of range ({constraint})")]
    OutOfRange {
        /// The environment variable name.
        name: &'static str,
        /// The violated constraint, as a static description.
        constraint: &'static str,
    },
    /// Two settings are individually valid but mutually inconsistent.
    #[error("operator settings are inconsistent: {reason}")]
    Inconsistent {
        /// Static description of the violated cross-field rule.
        reason: &'static str,
    },
    /// An eval slot admission entry is not usable.
    ///
    /// The slot registry is the operator's authorization boundary for detached
    /// eval, so a malformed entry fails startup rather than being admitted with
    /// the offending field ignored.
    #[error("AIPERF_OPERATOR_EVAL_SLOT_REGISTRY entry is not admissible: {reason}")]
    NotAdmissible {
        /// Static description of the violated admission rule.
        reason: &'static str,
    },
}

impl From<aiperf_core::env::CompressionSettingError> for ConfigError {
    fn from(error: aiperf_core::env::CompressionSettingError) -> Self {
        match error {
            aiperf_core::env::CompressionSettingError::NonUnicodeEnvironment => {
                Self::NonUnicodeEnvironment
            }
            aiperf_core::env::CompressionSettingError::InvalidType { name } => Self::InvalidType {
                name,
                expected: "integer",
            },
            aiperf_core::env::CompressionSettingError::OutOfRange { name, constraint } => {
                Self::OutOfRange { name, constraint }
            }
        }
    }
}

fn collect_process_environment(
    entries: impl IntoIterator<Item = (std::ffi::OsString, std::ffi::OsString)>,
) -> Result<BTreeMap<String, String>, ConfigError> {
    let mut env = BTreeMap::new();
    for (name, value) in entries {
        // Non-Unicode names cannot equal any supported ASCII setting name.
        let Ok(name) = name.into_string() else {
            continue;
        };
        match value.into_string() {
            Ok(value) => {
                env.insert(name, value);
            }
            Err(_) if name.starts_with("AIPERF_") => {
                return Err(ConfigError::NonUnicodeEnvironment);
            }
            Err(_) => {}
        }
    }
    Ok(env)
}

/// Reads a variable from a string map, preserving explicitly empty values.
///
/// `pydantic-settings` treats an unset variable as absent; an explicitly empty
/// string is a present-but-empty value for string fields and a parse failure
/// for numeric ones. Returning `None` only for a missing key preserves that.
fn raw<'a>(env: &'a BTreeMap<String, String>, name: &str) -> Option<&'a str> {
    env.get(name).map(String::as_str)
}

/// Reads a float setting under pydantic's default `allow_inf_nan=True`.
///
/// The grammar accepts `inf`/`nan`; the bound checks
/// ([`check_range_f64`]/[`check_positive_f64`]) then refuse NaN and any
/// out-of-range infinity with pydantic's comparison semantics, so an
/// unconstrained-above field such as `AIPERF_JOB_TIMEOUT_SECONDS` accepts
/// `inf` exactly as the Python operator does.
fn parse_f64(
    env: &BTreeMap<String, String>,
    name: &'static str,
    default: f64,
) -> Result<f64, ConfigError> {
    match raw(env, name) {
        None => Ok(default),
        Some(text) => aiperf_core::env::parse_oracle_float(text).ok_or(ConfigError::InvalidType {
            name,
            expected: "number",
        }),
    }
}

fn parse_i64(
    env: &BTreeMap<String, String>,
    name: &'static str,
    default: i64,
) -> Result<i64, ConfigError> {
    match raw(env, name) {
        None => Ok(default),
        Some(text) => aiperf_core::env::parse_python_int(text).ok_or(ConfigError::InvalidType {
            name,
            expected: "integer",
        }),
    }
}

fn parse_bool(
    env: &BTreeMap<String, String>,
    name: &'static str,
    default: bool,
) -> Result<bool, ConfigError> {
    match raw(env, name) {
        None => Ok(default),
        Some(text) => {
            aiperf_core::env::python_bool_spelling(text).ok_or(ConfigError::InvalidType {
                name,
                expected: "boolean",
            })
        }
    }
}

fn parse_string(env: &BTreeMap<String, String>, name: &str, default: &str) -> String {
    raw(env, name).unwrap_or(default).to_owned()
}

/// Pydantic's `Path` coercion: an empty string is the current directory.
///
/// `_ResultsSettings.DIR`, `_AdmissionSettings.CERT_FILE` and `KEY_FILE` are
/// declared `Path`/`Path | None` in the pinned operator, and pydantic turns
/// `""` into `Path(".")`. Keeping the empty path would make an explicitly
/// empty variable mean "no path" where the oracle means "the working
/// directory".
fn python_path(value: &str) -> PathBuf {
    if value.is_empty() {
        PathBuf::from(".")
    } else {
        PathBuf::from(value)
    }
}

fn parse_path(env: &BTreeMap<String, String>, name: &str, default: &str) -> PathBuf {
    python_path(raw(env, name).unwrap_or(default))
}

/// Reads the first present variable from an ordered alias list.
///
/// Mirrors `pydantic`'s `AliasChoices`: the first name that is present wins,
/// so the operator-prefixed spelling takes precedence over the bare one.
fn parse_string_alias(env: &BTreeMap<String, String>, names: &[&str], default: &str) -> String {
    for name in names {
        if let Some(value) = raw(env, name) {
            return value.to_owned();
        }
    }
    default.to_owned()
}

fn parse_bool_alias(
    env: &BTreeMap<String, String>,
    names: &[&'static str],
    default: bool,
) -> Result<bool, ConfigError> {
    for name in names {
        if raw(env, name).is_some() {
            return parse_bool(env, name, default);
        }
    }
    Ok(default)
}

/// Bounds follow pydantic's comparison semantics: every NaN comparison is
/// false, so NaN fails any declared `ge`/`le` bound — the explicit `is_nan`
/// check, since `value < min` alone would pass NaN — while an infinity fails
/// only the bound it exceeds (`inf` passes `ge=0` with no `le`, exactly as
/// the oracle accepts `AIPERF_JOB_TIMEOUT_SECONDS=inf`).
fn check_range_f64(
    name: &'static str,
    value: f64,
    min: Option<f64>,
    max: Option<f64>,
    constraint: &'static str,
) -> Result<f64, ConfigError> {
    if value.is_nan() || min.is_some_and(|min| value < min) || max.is_some_and(|max| value > max) {
        return Err(ConfigError::OutOfRange { name, constraint });
    }
    Ok(value)
}

fn check_range_i64(
    name: &'static str,
    value: i64,
    min: Option<i64>,
    max: Option<i64>,
    constraint: &'static str,
) -> Result<i64, ConfigError> {
    if min.is_some_and(|min| value < min) || max.is_some_and(|max| value > max) {
        return Err(ConfigError::OutOfRange { name, constraint });
    }
    Ok(value)
}

/// Enforce a strictly positive value, optionally capped.
///
/// Several settings declare `gt=0` rather than `ge=0`: a zero monitor interval
/// or download timeout is a spin, not a disabled feature. Keeping this distinct
/// from [`check_range_f64`] is what makes that distinction enforceable. The
/// checks use pydantic's semantics: NaN fails `gt`/`le` (the explicit
/// `is_nan` — every NaN comparison is false), while `inf` passes `gt=0` and
/// fails only a declared cap.
fn check_positive_f64(
    name: &'static str,
    value: f64,
    max: Option<f64>,
    constraint: &'static str,
) -> Result<f64, ConfigError> {
    if value.is_nan() || value <= 0.0 || max.is_some_and(|max| value > max) {
        return Err(ConfigError::OutOfRange { name, constraint });
    }
    Ok(value)
}

/// Namespaces an eval slot may never bind to.
///
/// `default` and `dynamo-system` are shared cluster namespaces, and `kube-*`
/// is reserved for the control plane. A registry entry naming one of them
/// would hand eval authority over infrastructure the administrator registry is
/// not allowed to allocate, so it is refused rather than admitted.
const PROTECTED_NAMESPACES: [&str; 2] = ["default", "dynamo-system"];
/// Prefix reserved for the Kubernetes control plane.
const PROTECTED_NAMESPACE_PREFIX: &str = "kube-";

/// Whether `value` is a namespace the eval registry may not allocate into.
///
/// Mirrors `_require_user_namespace`.
fn is_protected_namespace(value: &str) -> bool {
    PROTECTED_NAMESPACES.contains(&value) || value.starts_with(PROTECTED_NAMESPACE_PREFIX)
}

/// Wire shape of [`EvalSlotAdmission`]; its `TryFrom` owns admission.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct EvalSlotAdmissionWire {
    name: String,
    control_namespace: String,
    submission_namespaces: Vec<String>,
}

/// One admitted eval allocation slot.
///
/// Projected from the Helm chart's `eval.slots` value as a JSON list. The
/// camelCase field spellings are the chart's; `deny_unknown_fields` keeps a
/// chart typo from being silently ignored.
///
/// Deserialization enforces the Python registry's per-slot admission rules:
/// DNS-label names, a non-empty
/// and duplicate-free submission list, and no protected namespace on either
/// the control or a submission binding. The Python model is a frozen pydantic
/// model, so its validators run on construction; routing them through
/// `TryFrom` gives this port the same guarantee at its only construction
/// boundary — the registry JSON.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(try_from = "EvalSlotAdmissionWire")]
pub struct EvalSlotAdmission {
    /// Slot name; a DNS label.
    pub name: String,
    /// Trusted control namespace this slot binds to.
    pub control_namespace: String,
    /// Workload namespaces this slot may be submitted into.
    pub submission_namespaces: Vec<String>,
}

impl TryFrom<EvalSlotAdmissionWire> for EvalSlotAdmission {
    type Error = ConfigError;

    fn try_from(wire: EvalSlotAdmissionWire) -> Result<Self, Self::Error> {
        let EvalSlotAdmissionWire {
            name,
            control_namespace,
            submission_namespaces,
        } = wire;
        let not_admissible = |reason| ConfigError::NotAdmissible { reason };

        if !is_dns_label(&name) {
            return Err(not_admissible(
                "slot names must be DNS labels (1..=63 lowercase alphanumerics and '-')",
            ));
        }
        if !is_dns_label(&control_namespace) {
            return Err(not_admissible(
                "control namespaces must be DNS labels (1..=63 lowercase alphanumerics and '-')",
            ));
        }
        if is_protected_namespace(&control_namespace) {
            return Err(not_admissible(
                "eval allocation requires non-protected namespaces",
            ));
        }
        if submission_namespaces.is_empty() {
            return Err(not_admissible(
                "each slot requires at least one submission namespace",
            ));
        }
        if !submission_namespaces
            .iter()
            .all(|namespace| is_dns_label(namespace))
        {
            return Err(not_admissible(
                "submission namespaces must be DNS labels (1..=63 lowercase alphanumerics and '-')",
            ));
        }
        if submission_namespaces
            .iter()
            .any(|namespace| is_protected_namespace(namespace))
        {
            return Err(not_admissible(
                "eval allocation requires non-protected namespaces",
            ));
        }
        let mut seen: Vec<&str> = Vec::with_capacity(submission_namespaces.len());
        for namespace in &submission_namespaces {
            if seen.contains(&namespace.as_str()) {
                return Err(not_admissible(
                    "eval submission namespace bindings must be unique",
                ));
            }
            seen.push(namespace);
        }
        Ok(EvalSlotAdmission {
            name,
            control_namespace,
            submission_namespaces,
        })
    }
}

/// `MONITOR` group — `AIPERF_OPERATOR_MONITOR_`.
#[derive(Clone, Debug, PartialEq)]
pub struct MonitorSettings {
    /// Seconds between progress checks.
    pub interval: f64,
    /// Delay before the first progress check.
    pub initial_delay: f64,
    /// Settle time before re-reading a JobSet-less AIPerfJob.
    pub missing_jobset_settle_delay_seconds: f64,
}

/// `RESULTS` group — `AIPERF_RESULTS_`.
#[derive(Clone, Debug, PartialEq)]
pub struct ResultsSettings {
    /// Mounted PVC base directory.
    pub dir: PathBuf,
    /// Results-server port.
    pub server_port: u16,
    /// How long the results server waits for its Kubernetes client.
    pub k8s_init_timeout_sec: f64,
    /// Result-fetch retries.
    pub max_retries: i64,
    /// Seconds between result-fetch retries.
    pub retry_delay: f64,
    /// One controller file download.
    pub download_timeout_seconds: f64,
    /// Concurrent downloads per controller.
    pub download_max_concurrency: i64,
    /// Backoff cap.
    pub retry_max_delay_seconds: f64,
    /// Backoff factor.
    pub retry_backoff_multiplier: f64,
    /// Retention pass interval.
    pub cleanup_interval_seconds: f64,
    /// First retention pass delay.
    pub cleanup_initial_delay_seconds: f64,
    /// Minimum idle before a per-job retention timer runs.
    pub cleanup_idle_seconds: f64,
    /// Minimum response size compressed by the results API.
    pub gzip_minimum_size_bytes: i64,
    /// Retention age in days; 0 never cleans.
    pub ttl_days: i64,
    /// Store downloads compressed as `.zst`.
    pub compress_on_disk: bool,
    /// Per-run directories kept.
    pub retain_runs: i64,
    /// Age policy in days; 0 disables it. AND-ed with `retain_runs`.
    pub retain_days: i64,
    /// Window for converting a transient fetch failure into a retry.
    pub transient_fetch_retry_budget_sec: f64,
    /// Delay passed to the retry.
    pub transient_fetch_retry_delay_sec: f64,
    /// Re-samples of controller progress while records aggregate.
    pub phase_settle_attempts: i64,
    /// Delay between the re-samples.
    pub phase_settle_delay_sec: f64,
}

/// `PROGRESS` group — `AIPERF_OPERATOR_PROGRESS_`.
#[derive(Clone, Debug, PartialEq)]
pub struct ProgressSettings {
    /// Progress-API transient retries.
    pub max_retries: i64,
    /// Per-request timeout.
    pub request_timeout_seconds: f64,
    /// Initial retry backoff.
    pub initial_backoff_sec: f64,
    /// Retry backoff factor.
    pub backoff_multiplier: f64,
}

/// `RECONCILE` group — `AIPERF_OPERATOR_RECONCILE_`.
#[derive(Clone, Debug, PartialEq)]
pub struct ReconcileSettings {
    /// Optimistic-write conflict rebase delay.
    pub conflict_retry_delay_seconds: f64,
    /// Watch-event read and status-write retry delay.
    pub event_retry_delay_seconds: f64,
    /// Transient monitor and durable-state retry delay.
    pub persistence_retry_delay_seconds: f64,
    /// Identity-fenced state retry delay.
    pub state_retry_delay_seconds: f64,
    /// Resource-create and sweep-harvest retry delay.
    pub create_harvest_retry_delay_seconds: f64,
    /// Consecutive sweep-harvest attempts that make no durable progress before
    /// the operator records a terminal `HarvestStalled` condition.
    ///
    /// The budget counts stagnation, not failures: an attempt that lands
    /// additional result files resets it, so a slow cluster that keeps making
    /// progress is never terminalized. Twenty at the default 30 s retry delay
    /// is a ten-minute no-progress window. Raise it for a cluster whose results
    /// volume is slow enough that a single attempt can stall for longer.
    pub sweep_harvest_max_stagnant_attempts: i64,
    /// Expired AIPerfSweep deletion retry delay.
    pub ttl_delete_retry_delay_seconds: f64,
}

/// `SERVICE` group — `AIPERF_OPERATOR_`.
#[derive(Clone, Debug, PartialEq)]
pub struct OperatorServiceSettings {
    /// Base URL of the operator's results service, without a trailing slash.
    ///
    /// Stamped onto `AIPerfSweep.status.apiUrl` and `runsTruncated.fetchURL`.
    pub base_url: String,
}

impl OperatorServiceSettings {
    /// Resolve only the service group from an explicit environment map.
    ///
    /// Consumers that need just the operator URL use this instead of reading
    /// [`OperatorConfig::OPERATOR_BASE_URL_ENV`] raw, so the documented
    /// default applies when the variable is unset.
    pub fn from_map(env: &BTreeMap<String, String>) -> Self {
        OperatorConfig::service(env)
    }
}

/// `DASHBOARD` group — `AIPERF_DASHBOARD_`.
#[derive(Clone, Debug, PartialEq)]
pub struct DashboardSettings {
    /// Dashboard sidecar port; 0 means the sidecar is disabled or absent.
    pub port: u16,
    /// Whether the reverse proxy is enabled.
    ///
    /// Independent of `port`, so a chart that sets a port but not the proxy
    /// fails closed rather than proxying by accident.
    pub proxy_enabled: bool,
    /// Request body bound for the proxy; above this it answers 413 without
    /// contacting the sidecar.
    pub proxy_max_body_bytes: i64,
}

/// `ADMISSION` group — `AIPERF_ADMISSION_WEBHOOK_`.
#[derive(Clone, Debug, PartialEq)]
pub struct AdmissionSettings {
    /// Whether the validating webhook is registered.
    pub enabled: bool,
    /// Pod-local HTTPS bind port.
    pub port: u16,
    /// TLS certificate file; required when enabled.
    pub cert_file: Option<PathBuf>,
    /// TLS private key file; required when enabled.
    pub key_file: Option<PathBuf>,
    /// Certificate content polling interval; defaults to 60 seconds.
    pub file_check_interval_seconds: f64,
    /// Bound on one native validation subprocess.
    ///
    /// Kept under the apiserver's `timeoutSeconds` so the webhook always
    /// answers before the apiserver gives up.
    pub validate_timeout_seconds: f64,
    /// How a validator infrastructure failure (timeout, crash, or an
    /// out-of-contract answer) resolves into an admission verdict.
    ///
    /// Mirrors the chart's `admissionWebhook.failurePolicy`; the chart
    /// renders it into the `ValidatingWebhookConfiguration`. `Ignore` (the
    /// default) fails open so an outage of this opt-in feature never blocks
    /// unrelated submissions; `Fail` fails closed so the apiserver's
    /// `failurePolicy: Fail` actually rejects on a webhook-side error.
    pub failure_policy: AdmissionFailurePolicy,
}

/// The webhook's `failurePolicy`, matching the chart's spelling.
///
/// Parsed from `AIPERF_ADMISSION_WEBHOOK_FAILURE_POLICY` with the same
/// case-sensitive `Ignore`/`Fail` vocabulary the
/// `ValidatingWebhookConfiguration` accepts; an unknown spelling fails
/// startup rather than silently defaulting to one policy or the other.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AdmissionFailurePolicy {
    /// `Ignore`: admit on a validator infrastructure failure.
    Ignore,
    /// `Fail`: deny on a validator infrastructure failure.
    Fail,
}

impl AdmissionFailurePolicy {
    /// Parse the chart's case-sensitive spelling.
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "Ignore" => Some(Self::Ignore),
            "Fail" => Some(Self::Fail),
            _ => None,
        }
    }
}

/// Native sweep-controller polling, resolved with the oracle's scalar grammar.
///
/// The cancellation and missing-child deadlines are validated as cross-field
/// constraints only; the native reconciler does not implement those waits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SweepControllerSettings {
    /// Seconds between child phase reconciliation passes (default 5).
    pub child_poll_interval_seconds: f64,
}

impl SweepControllerSettings {
    /// `AIPERF_SWEEP_CONTROLLER_CANCEL_GRACE_SECONDS`.
    ///
    /// @env type: f64 (> 0 and <= 3600)
    /// @env default: const
    /// @env description: Seconds the sweep controller allows child jobs to stop after a sweep is cancelled.
    const SWEEP_CONTROLLER_CANCEL_GRACE_SECONDS_ENV: &str =
        "AIPERF_SWEEP_CONTROLLER_CANCEL_GRACE_SECONDS";
    const DEFAULT_SWEEP_CONTROLLER_CANCEL_GRACE_SECONDS: f64 = 120.0;

    /// `AIPERF_SWEEP_CONTROLLER_CHILD_MISSING_TIMEOUT_SECONDS`.
    ///
    /// @env type: f64 (> 0 and <= 3600)
    /// @env default: const
    /// @env description: Seconds a sweep child may be absent before the controller reports it missing rather than still starting.
    const SWEEP_CONTROLLER_CHILD_MISSING_TIMEOUT_SECONDS_ENV: &str =
        "AIPERF_SWEEP_CONTROLLER_CHILD_MISSING_TIMEOUT_SECONDS";
    const DEFAULT_SWEEP_CONTROLLER_CHILD_MISSING_TIMEOUT_SECONDS: f64 = 300.0;

    /// `AIPERF_SWEEP_CONTROLLER_CHILD_POLL_INTERVAL_SECONDS`.
    ///
    /// @env type: f64 (> 0 and <= 300)
    /// @env default: const
    /// @env description: Seconds between sweep child phase reconciliation passes. Must not exceed the cancel grace or child missing timeout.
    const SWEEP_CONTROLLER_CHILD_POLL_INTERVAL_SECONDS_ENV: &str =
        "AIPERF_SWEEP_CONTROLLER_CHILD_POLL_INTERVAL_SECONDS";
    const DEFAULT_SWEEP_CONTROLLER_CHILD_POLL_INTERVAL_SECONDS: f64 = 5.0;

    /// Resolve the sweep polling settings from the process environment.
    pub fn from_env() -> Result<Self, ConfigError> {
        Self::from_map(&collect_process_environment(std::env::vars_os())?)
    }

    /// Resolve and validate polling and its oracle cross-field constraints.
    pub fn from_map(env: &BTreeMap<String, String>) -> Result<Self, ConfigError> {
        let child_poll_interval_seconds = check_positive_f64(
            Self::SWEEP_CONTROLLER_CHILD_POLL_INTERVAL_SECONDS_ENV,
            parse_f64(
                env,
                Self::SWEEP_CONTROLLER_CHILD_POLL_INTERVAL_SECONDS_ENV,
                Self::DEFAULT_SWEEP_CONTROLLER_CHILD_POLL_INTERVAL_SECONDS,
            )?,
            Some(300.0),
            "> 0 and <= 300",
        )?;
        let cancel_grace = check_positive_f64(
            Self::SWEEP_CONTROLLER_CANCEL_GRACE_SECONDS_ENV,
            parse_f64(
                env,
                Self::SWEEP_CONTROLLER_CANCEL_GRACE_SECONDS_ENV,
                Self::DEFAULT_SWEEP_CONTROLLER_CANCEL_GRACE_SECONDS,
            )?,
            Some(3600.0),
            "> 0 and <= 3600",
        )?;
        let missing_timeout = check_positive_f64(
            Self::SWEEP_CONTROLLER_CHILD_MISSING_TIMEOUT_SECONDS_ENV,
            parse_f64(
                env,
                Self::SWEEP_CONTROLLER_CHILD_MISSING_TIMEOUT_SECONDS_ENV,
                Self::DEFAULT_SWEEP_CONTROLLER_CHILD_MISSING_TIMEOUT_SECONDS,
            )?,
            Some(3600.0),
            "> 0 and <= 3600",
        )?;
        if child_poll_interval_seconds > cancel_grace {
            return Err(ConfigError::OutOfRange {
                name: Self::SWEEP_CONTROLLER_CHILD_POLL_INTERVAL_SECONDS_ENV,
                constraint: "<= CANCEL_GRACE_SECONDS",
            });
        }
        if child_poll_interval_seconds > missing_timeout {
            return Err(ConfigError::OutOfRange {
                name: Self::SWEEP_CONTROLLER_CHILD_POLL_INTERVAL_SECONDS_ENV,
                constraint: "<= CHILD_MISSING_TIMEOUT_SECONDS",
            });
        }
        Ok(Self {
            child_poll_interval_seconds,
        })
    }
}

/// `EVAL` group — `AIPERF_OPERATOR_EVAL_`.
#[derive(Clone, Debug, PartialEq)]
pub struct EvalSettings {
    /// Admitted eval allocation slots; empty admits no detached eval.
    pub slot_registry: Vec<EvalSlotAdmission>,
}

/// `WATCHDOG` group — `AIPERF_K8S_WATCHDOG_*`.
///
/// The operator's pod-startup blocker policy (`_WatchdogSettings`): how long
/// a stable blocker may persist before a warning, then before the job fails.
/// Only the three fields the operator's monitor reads live here; the
/// controller-side poll/status/tick intervals are not operator settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WatchdogSettings {
    /// Seconds a startup blocker may remain stable before a warning.
    pub pending_threshold_seconds: f64,
    /// Seconds a non-recoverable blocker may remain stable before the job
    /// fails.
    pub pending_critical_threshold_seconds: f64,
    /// Restart count at which a stable `CrashLoopBackOff` is terminal.
    pub crashloop_restart_threshold: i64,
}

/// `CONTROLLER_HEARTBEAT` group — `AIPERF_K8S_CONTROLLER_HEARTBEAT_*`.
///
/// `_ControllerHeartbeatSettings`.
/// The expiry gates the main path into the monitor's broad recovery engine
/// (alongside a due `spec.timeoutSeconds` and an orphaned completion claim);
/// the interval is the controller's own emit cadence, carried here so the
/// cross-field rule (`expiry >= 2 * interval`) validates in one place.
///
/// No native producer refreshes the heartbeat annotation, so the freshness
/// check falls back to `metadata.creationTimestamp`. The settings remain for
/// that validation rule and for CRs whose controllers stamp the annotation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ControllerHeartbeatSettings {
    /// Seconds between controller progress heartbeats.
    pub interval_seconds: f64,
    /// Seconds without a heartbeat before the controller is considered gone.
    pub expiry_seconds: f64,
}

/// `DIAGNOSIS` settings consumed by operator completion.
///
/// `_DiagnosisSettings`, with the
/// `AIPERF_K8S_DIAGNOSIS_` prefix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiagnosisSettings {
    /// Seconds a Pending job may wait before it is flagged stalled; `1..=3600`.
    pub stalled_pending_threshold_seconds: f64,
    /// Seconds a Running job with no throughput and no completed requests may
    /// run before it is flagged stalled; `1..=3600`.
    pub stalled_running_threshold_seconds: f64,
    /// Error rate (fraction) above which a high-error-rate finding is
    /// reported; `0..=1`.
    pub high_error_rate_threshold: f64,
    /// Error rate at or above which a finished benchmark fails; in `(0, 1]`.
    pub fail_above_error_rate: f64,
    /// Multiplier on average latency above which p99 is flagged as a
    /// tail-latency outlier; `1..=1000`.
    pub high_latency_p99_multiplier: f64,
}

impl DiagnosisSettings {
    /// `AIPERF_K8S_DIAGNOSIS_STALLED_PENDING_THRESHOLD_SECONDS`.
    ///
    /// @env type: f64 (1..=3600)
    /// @env default: const
    /// @env description: Seconds a Pending job may wait before `kube debug` flags it as stalled.
    const K8S_DIAGNOSIS_STALLED_PENDING_THRESHOLD_SECONDS_ENV: &str =
        "AIPERF_K8S_DIAGNOSIS_STALLED_PENDING_THRESHOLD_SECONDS";
    const DEFAULT_K8S_DIAGNOSIS_STALLED_PENDING_THRESHOLD_SECONDS: f64 = 60.0;

    /// `AIPERF_K8S_DIAGNOSIS_STALLED_RUNNING_THRESHOLD_SECONDS`.
    ///
    /// @env type: f64 (1..=3600)
    /// @env default: const
    /// @env description: Seconds a Running job with no throughput and no completed requests may run before `kube debug` flags it as stalled.
    const K8S_DIAGNOSIS_STALLED_RUNNING_THRESHOLD_SECONDS_ENV: &str =
        "AIPERF_K8S_DIAGNOSIS_STALLED_RUNNING_THRESHOLD_SECONDS";
    const DEFAULT_K8S_DIAGNOSIS_STALLED_RUNNING_THRESHOLD_SECONDS: f64 = 30.0;

    /// `AIPERF_K8S_DIAGNOSIS_HIGH_ERROR_RATE_THRESHOLD`.
    ///
    /// @env type: f64 (0..=1)
    /// @env default: const
    /// @env description: Error rate (0.0-1.0) above which `kube debug` reports a high-error-rate finding.
    const K8S_DIAGNOSIS_HIGH_ERROR_RATE_THRESHOLD_ENV: &str =
        "AIPERF_K8S_DIAGNOSIS_HIGH_ERROR_RATE_THRESHOLD";
    const DEFAULT_K8S_DIAGNOSIS_HIGH_ERROR_RATE_THRESHOLD: f64 = 0.05;

    /// `AIPERF_K8S_DIAGNOSIS_HIGH_LATENCY_P99_MULTIPLIER`.
    ///
    /// @env type: f64 (1..=1000)
    /// @env default: const
    /// @env description: Multiplier on average latency above which `kube debug` flags p99 as a tail-latency outlier.
    const K8S_DIAGNOSIS_HIGH_LATENCY_P99_MULTIPLIER_ENV: &str =
        "AIPERF_K8S_DIAGNOSIS_HIGH_LATENCY_P99_MULTIPLIER";
    const DEFAULT_K8S_DIAGNOSIS_HIGH_LATENCY_P99_MULTIPLIER: f64 = 10.0;

    /// `AIPERF_K8S_DIAGNOSIS_FAIL_ABOVE_ERROR_RATE`.
    ///
    /// @env type: f64 (> 0 and <= 1)
    /// @env default: const
    /// @env description: Observed error rate at or above which the diagnosis engine reports the job as failing rather than degraded. 1.0 reports only a fully failed run.
    const K8S_DIAGNOSIS_FAIL_ABOVE_ERROR_RATE_ENV: &str =
        "AIPERF_K8S_DIAGNOSIS_FAIL_ABOVE_ERROR_RATE";
    const DEFAULT_K8S_DIAGNOSIS_FAIL_ABOVE_ERROR_RATE: f64 = 1.0;

    /// Read the `AIPERF_K8S_DIAGNOSIS_*` group from an explicit environment
    /// map. The operator and `aiperf kube debug` share this reader so a
    /// malformed override fails closed by name in both.
    pub fn from_map(env: &BTreeMap<String, String>) -> Result<Self, ConfigError> {
        Ok(Self {
            stalled_pending_threshold_seconds: check_range_f64(
                Self::K8S_DIAGNOSIS_STALLED_PENDING_THRESHOLD_SECONDS_ENV,
                parse_f64(
                    env,
                    Self::K8S_DIAGNOSIS_STALLED_PENDING_THRESHOLD_SECONDS_ENV,
                    Self::DEFAULT_K8S_DIAGNOSIS_STALLED_PENDING_THRESHOLD_SECONDS,
                )?,
                Some(1.0),
                Some(3600.0),
                ">= 1 and <= 3600",
            )?,
            stalled_running_threshold_seconds: check_range_f64(
                Self::K8S_DIAGNOSIS_STALLED_RUNNING_THRESHOLD_SECONDS_ENV,
                parse_f64(
                    env,
                    Self::K8S_DIAGNOSIS_STALLED_RUNNING_THRESHOLD_SECONDS_ENV,
                    Self::DEFAULT_K8S_DIAGNOSIS_STALLED_RUNNING_THRESHOLD_SECONDS,
                )?,
                Some(1.0),
                Some(3600.0),
                ">= 1 and <= 3600",
            )?,
            high_error_rate_threshold: check_range_f64(
                Self::K8S_DIAGNOSIS_HIGH_ERROR_RATE_THRESHOLD_ENV,
                parse_f64(
                    env,
                    Self::K8S_DIAGNOSIS_HIGH_ERROR_RATE_THRESHOLD_ENV,
                    Self::DEFAULT_K8S_DIAGNOSIS_HIGH_ERROR_RATE_THRESHOLD,
                )?,
                Some(0.0),
                Some(1.0),
                ">= 0 and <= 1",
            )?,
            fail_above_error_rate: check_positive_f64(
                Self::K8S_DIAGNOSIS_FAIL_ABOVE_ERROR_RATE_ENV,
                parse_f64(
                    env,
                    Self::K8S_DIAGNOSIS_FAIL_ABOVE_ERROR_RATE_ENV,
                    Self::DEFAULT_K8S_DIAGNOSIS_FAIL_ABOVE_ERROR_RATE,
                )?,
                Some(1.0),
                "> 0 and <= 1",
            )?,
            high_latency_p99_multiplier: check_range_f64(
                Self::K8S_DIAGNOSIS_HIGH_LATENCY_P99_MULTIPLIER_ENV,
                parse_f64(
                    env,
                    Self::K8S_DIAGNOSIS_HIGH_LATENCY_P99_MULTIPLIER_ENV,
                    Self::DEFAULT_K8S_DIAGNOSIS_HIGH_LATENCY_P99_MULTIPLIER,
                )?,
                Some(1.0),
                Some(1000.0),
                ">= 1 and <= 1000",
            )?,
        })
    }
}

/// The operator's complete environment configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct OperatorConfig {
    /// End-to-end benchmark timeout in seconds; 0 means no timeout.
    pub job_timeout_seconds: f64,
    /// Restart count before a warning event.
    pub pod_restart_threshold: i64,
    /// Prometheus port; 0 disables the metrics server.
    pub metrics_port: u16,
    /// Native endpoint-probe timeout; also budgets the materializer child.
    pub endpoint_check_timeout: f64,
    /// Total DNS attempts for the endpoint probe.
    pub endpoint_check_dns_retries: i64,
    /// Seconds between DNS attempts.
    pub endpoint_check_dns_retry_delay: f64,
    /// Total preflight budget.
    pub preflight_timeout: f64,
    /// Fail (instead of warn) resource-capacity preflight checks when the
    /// cluster provably cannot fit the benchmark. Opt-in; CI chaos/audit
    /// paths set it so a scheduling-capacity regression fails fast with a
    /// diagnosable message instead of hanging at Pending until the test
    /// timeout. Ports the Python AIPerf operator's
    /// `PREFLIGHT_STRICT_RESOURCES`.
    pub preflight_strict_resources: bool,
    /// Strict-mode capacity observation window in seconds. On an
    /// allocatable-level shortfall the operator polls node capacity for this
    /// long and rejects the job only when NO sample in the window fits.
    /// Ports `PREFLIGHT_STRICT_CONFIRM_SECONDS`.
    pub preflight_strict_confirm_seconds: f64,
    /// Bound on the process-wide client cache.
    pub client_cache_max_entries: i64,
    /// How long the completion claim suppresses terminal failure stamps.
    pub completion_claim_trust_window_seconds: f64,
    /// Wait between ConfigMap create and JobSet create.
    pub configmap_propagation_delay_seconds: f64,
    /// Whether results-server mutating routes are enabled.
    pub mutating_routes_enabled: bool,
    /// Bearer token gating the mutating routes; empty fails closed even when
    /// the routes are enabled.
    pub mutating_routes_token: String,
    /// UI banner cluster label; empty falls back to the server version.
    pub cluster_name: String,
    /// Operator identity used to claim namespaces via the `aiperf-operator` Lease.
    ///
    /// Empty (the default) means this is the cluster-wide global operator: it
    /// writes no Lease and reconciles every namespace no scoped operator has
    /// claimed. A non-empty value makes this a scoped operator.
    ///
    /// Read by the `aiperf kube` client too, so the name lives in the shared
    /// `AIPERF_OPERATOR_` prefix rather than the monitor/results groups.
    pub operator_id: String,
    /// Duration in seconds of the namespace-ownership Lease.
    pub claim_lease_seconds: i64,
    /// `MONITOR` group.
    pub monitor: MonitorSettings,
    /// `RESULTS` group.
    pub results: ResultsSettings,
    /// `PROGRESS` group.
    pub progress: ProgressSettings,
    /// `RECONCILE` group.
    pub reconcile: ReconcileSettings,
    /// `SERVICE` group.
    pub service: OperatorServiceSettings,
    /// `DASHBOARD` group.
    pub dashboard: DashboardSettings,
    /// `ADMISSION` group.
    pub admission: AdmissionSettings,
    /// `EVAL` group.
    pub eval: EvalSettings,
    /// `DIAGNOSIS` group.
    pub diagnosis: DiagnosisSettings,
    /// `WATCHDOG` group.
    pub watchdog: WatchdogSettings,
    /// `CONTROLLER_HEARTBEAT` group.
    pub controller_heartbeat: ControllerHeartbeatSettings,
}

impl OperatorConfig {
    /// `AIPERF_CLIENT_CACHE_MAX_ENTRIES`.
    ///
    /// @env type: i64 (1..=100000)
    /// @env default: const
    /// @env description: Upper bound on each process-wide operator handler cache in the operator's HTTP client cache (cached ProgressClients, unset cancellation events, latched completion-claim timestamps). Eviction is FIFO/LRU per cache and is loss-tolerant by construction: a ProgressClient is re-created on demand, a SET cancellation flag is never evicted, and a claim timestamp falls back to the durable COMPLETION_CLAIMED annotation on the CR. Raise it on operators that reconcile more than this many AIPerfJobs concurrently.
    const CLIENT_CACHE_MAX_ENTRIES_ENV: &str = "AIPERF_CLIENT_CACHE_MAX_ENTRIES";
    const DEFAULT_CLIENT_CACHE_MAX_ENTRIES: i64 = 200;

    /// `AIPERF_CLUSTER_NAME`.
    ///
    /// @env type: string
    /// @env default: const
    /// @env description: Optional human-readable cluster name surfaced in the UI top banner (e.g. 'dgx-prod', 'kind-aiperf'). When unset the banner falls back to the Kubernetes server version. Set via AIPERF_CLUSTER_NAME on the operator deployment.
    const CLUSTER_NAME_ENV: &str = "AIPERF_CLUSTER_NAME";
    const DEFAULT_CLUSTER_NAME: &str = "";

    /// `AIPERF_COMPLETION_CLAIM_TRUST_WINDOW_SECONDS`.
    ///
    /// @env type: f64 (> 0)
    /// @env default: const
    /// @env description: How long (seconds, measured from the claim timestamp) the ``aiperf.nvidia.com/completion-claimed`` annotation may suppress the ``spec.timeoutSeconds`` FAILED stamp and the 'JobSet not found' FAILED stamp in the monitor. The annotation lives on CR metadata, which any AIPerfJob editor can write, so trusting it without bound would let a forged or orphaned value disable terminal-phase enforcement forever. Deliberately NOT derived from ``spec.timeoutSeconds``: the window has to cover post-benchmark result draining (fetch + retries + retention), which is unrelated to — and routinely longer than — a short benchmark deadline, and a claim is only ever stamped after completion evidence. A timestamp at most 60 seconds in the future is tolerated for peer-operator clock skew; farther-future claims are ignored independently of this window, including when it is infinite. Crash-after-claim converges through orphan-claim recovery on the next monitor tick rather than through this window.
    const COMPLETION_CLAIM_TRUST_WINDOW_SECONDS_ENV: &str =
        "AIPERF_COMPLETION_CLAIM_TRUST_WINDOW_SECONDS";
    const DEFAULT_COMPLETION_CLAIM_TRUST_WINDOW_SECONDS: f64 = 900.0;

    /// `AIPERF_CONFIGMAP_PROPAGATION_DELAY_SECONDS`.
    ///
    /// @env type: f64 (0..=60)
    /// @env default: const
    /// @env description: Seconds to wait after creating the benchmark ConfigMap before creating the JobSet. Allows kubelet caches on worker nodes to sync the ConfigMap before pods start mounting it, preventing FailedMount races on first deployment with a freshly pulled image.
    const CONFIGMAP_PROPAGATION_DELAY_SECONDS_ENV: &str =
        "AIPERF_CONFIGMAP_PROPAGATION_DELAY_SECONDS";
    const DEFAULT_CONFIGMAP_PROPAGATION_DELAY_SECONDS: f64 = 10.0;

    /// `AIPERF_ENDPOINT_CHECK_DNS_RETRIES`.
    ///
    /// @env type: i64 (1..=10)
    /// @env default: const
    /// @env description: Total native endpoint DNS trials (integer 1..=10); also budgets the materializer process. Retries only DNS failures; invalid values refuse materialization and validation, including when the probe is skipped.
    pub const ENDPOINT_CHECK_DNS_RETRIES_ENV: &str = "AIPERF_ENDPOINT_CHECK_DNS_RETRIES";
    /// Default total number of endpoint DNS trials.
    pub const DEFAULT_ENDPOINT_CHECK_DNS_RETRIES: i64 = 3;

    /// `AIPERF_ENDPOINT_CHECK_DNS_RETRY_DELAY`.
    ///
    /// @env type: f64 (0.5..=60.0)
    /// @env default: const
    /// @env description: Seconds between failed native endpoint DNS trials; also budgets the materializer process. Finite 0.5..=60. No delay after the final attempt; invalid values refuse materialization and validation, including when the probe is skipped.
    pub const ENDPOINT_CHECK_DNS_RETRY_DELAY_ENV: &str = "AIPERF_ENDPOINT_CHECK_DNS_RETRY_DELAY";
    /// Default delay between endpoint DNS trials.
    pub const DEFAULT_ENDPOINT_CHECK_DNS_RETRY_DELAY: f64 = 5.0;

    /// `AIPERF_ENDPOINT_CHECK_TIMEOUT`.
    ///
    /// @env type: f64 (<= 300 and > 0)
    /// @env default: const
    /// @env description: Native endpoint HTTP/DNS attempt timeout in seconds; also budgets the materializer process. Finite > 0 and <= 300. Invalid values refuse materialization and validation, including when the probe is skipped.
    pub const ENDPOINT_CHECK_TIMEOUT_ENV: &str = "AIPERF_ENDPOINT_CHECK_TIMEOUT";
    /// Default endpoint probe attempt timeout in seconds.
    pub const DEFAULT_ENDPOINT_CHECK_TIMEOUT: f64 = 10.0;

    /// `AIPERF_JOB_TIMEOUT_SECONDS`.
    ///
    /// @env type: f64 (>= 0)
    /// @env default: const
    /// @env description: Job timeout in seconds (0 = no timeout)
    const JOB_TIMEOUT_SECONDS_ENV: &str = "AIPERF_JOB_TIMEOUT_SECONDS";
    const DEFAULT_JOB_TIMEOUT_SECONDS: f64 = 0.0;

    /// `AIPERF_METRICS_PORT`.
    ///
    /// @env type: u16 (0..=65535)
    /// @env default: const
    /// @env description: Port for the Prometheus /metrics endpoint exposed by the operator process. Set to 0 to disable. Scraped by ServiceMonitor.
    const METRICS_PORT_ENV: &str = "AIPERF_METRICS_PORT";
    const DEFAULT_METRICS_PORT: i64 = 9090;

    /// `AIPERF_MUTATING_ROUTES_ENABLED`.
    ///
    /// @env type: bool
    /// @env default: same as AIPERF_OPERATOR_MUTATING_ROUTES_ENABLED
    /// @env description: Compatibility alias for `AIPERF_OPERATOR_MUTATING_ROUTES_ENABLED`; lower precedence when both are set.
    const MUTATING_ROUTES_ENABLED_ENV: &str = "AIPERF_MUTATING_ROUTES_ENABLED";

    /// `AIPERF_MUTATING_ROUTES_TOKEN`.
    ///
    /// @env type: string
    /// @env default: same as AIPERF_OPERATOR_MUTATING_ROUTES_TOKEN
    /// @env description: Compatibility alias for `AIPERF_OPERATOR_MUTATING_ROUTES_TOKEN`; lower precedence when both are set.
    const MUTATING_ROUTES_TOKEN_ENV: &str = "AIPERF_MUTATING_ROUTES_TOKEN";

    /// `AIPERF_OPERATOR_CLAIM_LEASE_SECONDS`.
    ///
    /// @env type: i64 (10..=86400)
    /// @env default: const
    /// @env description: Duration in seconds of the namespace-ownership Lease. Renewed at one third of this interval. Deliberately long so a crash-looping scoped operator keeps its namespaces across restarts; only an uninstall lets the claim lapse to the global operator.
    const OPERATOR_CLAIM_LEASE_SECONDS_ENV: &str = "AIPERF_OPERATOR_CLAIM_LEASE_SECONDS";
    const DEFAULT_OPERATOR_CLAIM_LEASE_SECONDS: i64 = 300;

    /// `AIPERF_OPERATOR_ID`.
    ///
    /// @env type: string
    /// @env default: const
    /// @env description: Operator identity used to claim namespaces via a coordination.k8s.io Lease named 'aiperf-operator'. Empty (the default) means this is the cluster-wide global operator: it writes no Lease and reconciles every namespace no scoped operator has claimed. Set a unique id to run a scoped operator alongside the global one.
    const OPERATOR_ID_ENV: &str = "AIPERF_OPERATOR_ID";
    const DEFAULT_OPERATOR_ID: &str = "";

    /// `AIPERF_OPERATOR_MUTATING_ROUTES_ENABLED`.
    ///
    /// @env type: bool
    /// @env default: const
    /// @env description: Enable results-server HTTP routes that mutate Kubernetes state. Defaults false so read-only results APIs remain exposed while POST routes fail closed unless an operator explicitly opts in.
    const OPERATOR_MUTATING_ROUTES_ENABLED_ENV: &str = "AIPERF_OPERATOR_MUTATING_ROUTES_ENABLED";
    const DEFAULT_OPERATOR_MUTATING_ROUTES_ENABLED: bool = false;

    /// `AIPERF_OPERATOR_MUTATING_ROUTES_TOKEN`.
    ///
    /// @env type: string
    /// @env default: const
    /// @env description: Bearer token required by enabled results-server mutating routes. Leave empty to fail closed even when MUTATING_ROUTES_ENABLED is true.
    const OPERATOR_MUTATING_ROUTES_TOKEN_ENV: &str = "AIPERF_OPERATOR_MUTATING_ROUTES_TOKEN";
    const DEFAULT_OPERATOR_MUTATING_ROUTES_TOKEN: &str = "";

    /// `AIPERF_POD_RESTART_THRESHOLD`.
    ///
    /// @env type: i64 (0..=100)
    /// @env default: const
    /// @env description: Pod restart count before emitting a warning event
    const POD_RESTART_THRESHOLD_ENV: &str = "AIPERF_POD_RESTART_THRESHOLD";
    const DEFAULT_POD_RESTART_THRESHOLD: i64 = 3;

    /// `AIPERF_PREFLIGHT_STRICT_CONFIRM_SECONDS`.
    ///
    /// @env type: f64 (0..=120)
    /// @env default: const
    /// @env description: Length of the strict-mode capacity observation window. On an allocatable-level shortfall the operator polls node capacity for this many seconds and permanently rejects the job only when NO sample in the window fits; any fitting sample (a CI test floor restored between kubelet re-assertions, a recovering NotReady/tainted node, an autoscaler mid-scale-up) downgrades to the normal WARN/PASS evaluation. Advertised allocatable is a changing snapshot, so a single read cannot prove a job can never fit. Keep below AIPERF_PREFLIGHT_TIMEOUT to leave budget for the polling.
    const PREFLIGHT_STRICT_CONFIRM_SECONDS_ENV: &str = "AIPERF_PREFLIGHT_STRICT_CONFIRM_SECONDS";
    const DEFAULT_PREFLIGHT_STRICT_CONFIRM_SECONDS: f64 = 12.0;

    /// `AIPERF_PREFLIGHT_STRICT_RESOURCES`.
    ///
    /// @env type: bool
    /// @env default: const
    /// @env description: Fail resource-capacity preflight checks (instead of WARN) when the cluster provably cannot fit the benchmark: required CPU or memory exceeds total schedulable allocatable, so the JobSet pods would stay Pending no matter how long the monitor waits. Transient free-capacity shortfalls (capacity booked by pods that may release it) still WARN. Defaults false so production deployments keep the flexible WARN-and-proceed behavior; Opt in to fail fast with a diagnosable message instead of hanging at Pending.
    const PREFLIGHT_STRICT_RESOURCES_ENV: &str = "AIPERF_PREFLIGHT_STRICT_RESOURCES";
    const DEFAULT_PREFLIGHT_STRICT_RESOURCES: bool = false;

    /// `AIPERF_PREFLIGHT_TIMEOUT`.
    ///
    /// @env type: f64 (<= 120 and > 0)
    /// @env default: const
    /// @env description: Seconds to wait for all pre-flight checks to complete
    const PREFLIGHT_TIMEOUT_ENV: &str = "AIPERF_PREFLIGHT_TIMEOUT";
    const DEFAULT_PREFLIGHT_TIMEOUT: f64 = 30.0;

    /// Read the configuration from this process's environment.
    pub fn from_env() -> Result<Self, ConfigError> {
        Self::from_map(&collect_process_environment(std::env::vars_os())?)
    }

    /// Read the configuration from an explicit environment map.
    ///
    /// Unknown keys are ignored, matching the root settings object's
    /// `extra="allow"`.
    pub fn from_map(env: &BTreeMap<String, String>) -> Result<Self, ConfigError> {
        let results = Self::results(env)?;
        let config = Self {
            job_timeout_seconds: check_range_f64(
                Self::JOB_TIMEOUT_SECONDS_ENV,
                parse_f64(
                    env,
                    Self::JOB_TIMEOUT_SECONDS_ENV,
                    Self::DEFAULT_JOB_TIMEOUT_SECONDS,
                )?,
                Some(0.0),
                None,
                ">= 0",
            )?,
            pod_restart_threshold: check_range_i64(
                Self::POD_RESTART_THRESHOLD_ENV,
                parse_i64(
                    env,
                    Self::POD_RESTART_THRESHOLD_ENV,
                    Self::DEFAULT_POD_RESTART_THRESHOLD,
                )?,
                Some(0),
                Some(100),
                "0..=100",
            )?,
            metrics_port: u16::try_from(check_range_i64(
                Self::METRICS_PORT_ENV,
                parse_i64(env, Self::METRICS_PORT_ENV, Self::DEFAULT_METRICS_PORT)?,
                Some(0),
                Some(65535),
                "0..=65535",
            )?)
            .map_err(|_| ConfigError::OutOfRange {
                name: Self::METRICS_PORT_ENV,
                constraint: "0..=65535",
            })?,
            endpoint_check_timeout: check_positive_f64(
                Self::ENDPOINT_CHECK_TIMEOUT_ENV,
                parse_f64(
                    env,
                    Self::ENDPOINT_CHECK_TIMEOUT_ENV,
                    Self::DEFAULT_ENDPOINT_CHECK_TIMEOUT,
                )?,
                Some(300.0),
                "> 0 and <= 300",
            )?,
            endpoint_check_dns_retries: check_range_i64(
                Self::ENDPOINT_CHECK_DNS_RETRIES_ENV,
                parse_i64(
                    env,
                    Self::ENDPOINT_CHECK_DNS_RETRIES_ENV,
                    Self::DEFAULT_ENDPOINT_CHECK_DNS_RETRIES,
                )?,
                Some(1),
                Some(10),
                "1..=10",
            )?,
            endpoint_check_dns_retry_delay: check_range_f64(
                Self::ENDPOINT_CHECK_DNS_RETRY_DELAY_ENV,
                parse_f64(
                    env,
                    Self::ENDPOINT_CHECK_DNS_RETRY_DELAY_ENV,
                    Self::DEFAULT_ENDPOINT_CHECK_DNS_RETRY_DELAY,
                )?,
                Some(0.5),
                Some(60.0),
                "0.5..=60",
            )?,
            preflight_timeout: check_positive_f64(
                Self::PREFLIGHT_TIMEOUT_ENV,
                parse_f64(
                    env,
                    Self::PREFLIGHT_TIMEOUT_ENV,
                    Self::DEFAULT_PREFLIGHT_TIMEOUT,
                )?,
                Some(120.0),
                "> 0 and <= 120",
            )?,
            preflight_strict_resources: parse_bool(
                env,
                Self::PREFLIGHT_STRICT_RESOURCES_ENV,
                Self::DEFAULT_PREFLIGHT_STRICT_RESOURCES,
            )?,
            preflight_strict_confirm_seconds: check_range_f64(
                Self::PREFLIGHT_STRICT_CONFIRM_SECONDS_ENV,
                parse_f64(
                    env,
                    Self::PREFLIGHT_STRICT_CONFIRM_SECONDS_ENV,
                    Self::DEFAULT_PREFLIGHT_STRICT_CONFIRM_SECONDS,
                )?,
                Some(0.0),
                Some(120.0),
                "0..=120",
            )?,
            client_cache_max_entries: check_range_i64(
                Self::CLIENT_CACHE_MAX_ENTRIES_ENV,
                parse_i64(
                    env,
                    Self::CLIENT_CACHE_MAX_ENTRIES_ENV,
                    Self::DEFAULT_CLIENT_CACHE_MAX_ENTRIES,
                )?,
                Some(1),
                Some(100_000),
                "1..=100000",
            )?,
            completion_claim_trust_window_seconds: check_positive_f64(
                Self::COMPLETION_CLAIM_TRUST_WINDOW_SECONDS_ENV,
                parse_f64(
                    env,
                    Self::COMPLETION_CLAIM_TRUST_WINDOW_SECONDS_ENV,
                    Self::DEFAULT_COMPLETION_CLAIM_TRUST_WINDOW_SECONDS,
                )?,
                None,
                "> 0",
            )?,
            configmap_propagation_delay_seconds: check_range_f64(
                Self::CONFIGMAP_PROPAGATION_DELAY_SECONDS_ENV,
                parse_f64(
                    env,
                    Self::CONFIGMAP_PROPAGATION_DELAY_SECONDS_ENV,
                    Self::DEFAULT_CONFIGMAP_PROPAGATION_DELAY_SECONDS,
                )?,
                Some(0.0),
                Some(60.0),
                "0..=60",
            )?,
            mutating_routes_enabled: parse_bool_alias(
                env,
                &[
                    Self::OPERATOR_MUTATING_ROUTES_ENABLED_ENV,
                    Self::MUTATING_ROUTES_ENABLED_ENV,
                ],
                Self::DEFAULT_OPERATOR_MUTATING_ROUTES_ENABLED,
            )?,
            mutating_routes_token: parse_string_alias(
                env,
                &[
                    Self::OPERATOR_MUTATING_ROUTES_TOKEN_ENV,
                    Self::MUTATING_ROUTES_TOKEN_ENV,
                ],
                Self::DEFAULT_OPERATOR_MUTATING_ROUTES_TOKEN,
            ),
            cluster_name: parse_string(env, Self::CLUSTER_NAME_ENV, Self::DEFAULT_CLUSTER_NAME),
            operator_id: parse_string(env, Self::OPERATOR_ID_ENV, Self::DEFAULT_OPERATOR_ID),
            claim_lease_seconds: check_range_i64(
                Self::OPERATOR_CLAIM_LEASE_SECONDS_ENV,
                parse_i64(
                    env,
                    Self::OPERATOR_CLAIM_LEASE_SECONDS_ENV,
                    Self::DEFAULT_OPERATOR_CLAIM_LEASE_SECONDS,
                )?,
                Some(10),
                Some(86_400),
                "10..=86400",
            )?,
            monitor: Self::monitor(env)?,
            results,
            progress: Self::progress(env)?,
            reconcile: Self::reconcile(env)?,
            service: Self::service(env),
            dashboard: Self::dashboard(env)?,
            admission: Self::admission(env)?,
            eval: Self::eval(env)?,
            diagnosis: DiagnosisSettings::from_map(env)?,
            watchdog: Self::watchdog(env)?,
            controller_heartbeat: Self::controller_heartbeat(env)?,
        };
        Ok(config)
    }

    /// `AIPERF_OPERATOR_MONITOR_INITIAL_DELAY`.
    ///
    /// @env type: f64 (0..=300)
    /// @env default: const
    /// @env description: Seconds before first progress check after job creation
    const OPERATOR_MONITOR_INITIAL_DELAY_ENV: &str = "AIPERF_OPERATOR_MONITOR_INITIAL_DELAY";
    const DEFAULT_OPERATOR_MONITOR_INITIAL_DELAY: f64 = 5.0;

    /// `AIPERF_OPERATOR_MONITOR_INTERVAL`.
    ///
    /// @env type: f64 (<= 3600 and > 0)
    /// @env default: const
    /// @env description: Seconds between progress checks
    const OPERATOR_MONITOR_INTERVAL_ENV: &str = "AIPERF_OPERATOR_MONITOR_INTERVAL";
    const DEFAULT_OPERATOR_MONITOR_INTERVAL: f64 = 10.0;

    /// `AIPERF_OPERATOR_MONITOR_MISSING_JOBSET_SETTLE_DELAY_SECONDS`.
    ///
    /// @env type: f64 (0..=60)
    /// @env default: const
    /// @env description: Seconds to wait before re-reading an AIPerfJob whose JobSet disappeared, allowing a concurrent completion status patch to settle.
    const OPERATOR_MONITOR_MISSING_JOBSET_SETTLE_DELAY_SECONDS_ENV: &str =
        "AIPERF_OPERATOR_MONITOR_MISSING_JOBSET_SETTLE_DELAY_SECONDS";
    const DEFAULT_OPERATOR_MONITOR_MISSING_JOBSET_SETTLE_DELAY_SECONDS: f64 = 2.0;

    fn monitor(env: &BTreeMap<String, String>) -> Result<MonitorSettings, ConfigError> {
        Ok(MonitorSettings {
            interval: check_positive_f64(
                Self::OPERATOR_MONITOR_INTERVAL_ENV,
                parse_f64(
                    env,
                    Self::OPERATOR_MONITOR_INTERVAL_ENV,
                    Self::DEFAULT_OPERATOR_MONITOR_INTERVAL,
                )?,
                Some(3600.0),
                "> 0 and <= 3600",
            )?,
            initial_delay: check_range_f64(
                Self::OPERATOR_MONITOR_INITIAL_DELAY_ENV,
                parse_f64(
                    env,
                    Self::OPERATOR_MONITOR_INITIAL_DELAY_ENV,
                    Self::DEFAULT_OPERATOR_MONITOR_INITIAL_DELAY,
                )?,
                Some(0.0),
                Some(300.0),
                "0..=300",
            )?,
            missing_jobset_settle_delay_seconds: check_range_f64(
                Self::OPERATOR_MONITOR_MISSING_JOBSET_SETTLE_DELAY_SECONDS_ENV,
                parse_f64(
                    env,
                    Self::OPERATOR_MONITOR_MISSING_JOBSET_SETTLE_DELAY_SECONDS_ENV,
                    Self::DEFAULT_OPERATOR_MONITOR_MISSING_JOBSET_SETTLE_DELAY_SECONDS,
                )?,
                Some(0.0),
                Some(60.0),
                "0..=60",
            )?,
        })
    }

    /// `AIPERF_RESULTS_CLEANUP_IDLE_SECONDS`.
    ///
    /// @env type: f64 (0..=604800)
    /// @env default: const
    /// @env description: Minimum idle seconds before a per-job result-retention timer runs.
    const RESULTS_CLEANUP_IDLE_SECONDS_ENV: &str = "AIPERF_RESULTS_CLEANUP_IDLE_SECONDS";
    const DEFAULT_RESULTS_CLEANUP_IDLE_SECONDS: f64 = 3600.0;

    /// `AIPERF_RESULTS_CLEANUP_INITIAL_DELAY_SECONDS`.
    ///
    /// @env type: f64 (0..=604800)
    /// @env default: const
    /// @env description: Seconds before the first per-job result-retention pass.
    const RESULTS_CLEANUP_INITIAL_DELAY_SECONDS_ENV: &str =
        "AIPERF_RESULTS_CLEANUP_INITIAL_DELAY_SECONDS";
    const DEFAULT_RESULTS_CLEANUP_INITIAL_DELAY_SECONDS: f64 = 3600.0;

    /// `AIPERF_RESULTS_CLEANUP_INTERVAL_SECONDS`.
    ///
    /// @env type: f64 (<= 604800 and > 0)
    /// @env default: const
    /// @env description: Seconds between job and sweep result-retention passes.
    const RESULTS_CLEANUP_INTERVAL_SECONDS_ENV: &str = "AIPERF_RESULTS_CLEANUP_INTERVAL_SECONDS";
    const DEFAULT_RESULTS_CLEANUP_INTERVAL_SECONDS: f64 = 86400.0;

    /// `AIPERF_RESULTS_COMPRESS_ON_DISK`.
    ///
    /// @env type: bool
    /// @env default: const
    /// @env description: Store downloaded result files as zstd-compressed (.zst) on disk
    const RESULTS_COMPRESS_ON_DISK_ENV: &str = "AIPERF_RESULTS_COMPRESS_ON_DISK";
    const DEFAULT_RESULTS_COMPRESS_ON_DISK: bool = true;

    /// `AIPERF_RESULTS_DIR`.
    ///
    /// @env type: path
    /// @env default: null
    /// @env description: Overrides the result-role root directory. Site-specific defaults when unset: /results for the direct-mode controller sidecar and native --kube-results-sidecar listing/download endpoints and the sweep sampling-design artifact path; /data for the archive API's ResultArchive root. Non-Unicode values pass through unchanged (read_raw_os, matching std::env::var_os).
    pub const RESULTS_DIR_ENV: &str = "AIPERF_RESULTS_DIR";

    /// `AIPERF_RESULTS_DOWNLOAD_MAX_CONCURRENCY`.
    ///
    /// @env type: i64 (1..=128)
    /// @env default: const
    /// @env description: Maximum result files downloaded concurrently from one controller.
    const RESULTS_DOWNLOAD_MAX_CONCURRENCY_ENV: &str = "AIPERF_RESULTS_DOWNLOAD_MAX_CONCURRENCY";
    const DEFAULT_RESULTS_DOWNLOAD_MAX_CONCURRENCY: i64 = 5;

    /// `AIPERF_RESULTS_DOWNLOAD_TIMEOUT_SECONDS`.
    ///
    /// @env type: f64 (<= 3600 and > 0)
    /// @env default: const
    /// @env description: Total timeout in seconds for one controller result-file download.
    const RESULTS_DOWNLOAD_TIMEOUT_SECONDS_ENV: &str = "AIPERF_RESULTS_DOWNLOAD_TIMEOUT_SECONDS";
    const DEFAULT_RESULTS_DOWNLOAD_TIMEOUT_SECONDS: f64 = 300.0;

    /// `AIPERF_RESULTS_GZIP_MINIMUM_SIZE_BYTES`.
    ///
    /// @env type: i64 (0..=1048576)
    /// @env default: const
    /// @env description: Smallest buffered results-server response body, in bytes, that the response compressor gzips (Python AIPerf's `GZipMiddleware(minimum_size=...)`). A body below the floor, a streamed body, and a body that already declares a `Content-Encoding` are served untouched. Unset falls back to the default; a non-UTF-8, non-integer, or out-of-range (not 0..=1048576) value fails results-server startup.
    pub const RESULTS_GZIP_MINIMUM_SIZE_BYTES_ENV: &str = "AIPERF_RESULTS_GZIP_MINIMUM_SIZE_BYTES";
    /// Default minimum results response size compressed with gzip.
    pub const DEFAULT_RESULTS_GZIP_MINIMUM_SIZE_BYTES: i64 = 500;

    /// `AIPERF_RESULTS_K8S_INIT_TIMEOUT_SEC`.
    ///
    /// @env type: f64 (<= 120 and > 0)
    /// @env default: const
    /// @env description: Seconds the results-server waits for its Kubernetes client to initialize at startup before giving up and serving PVC-only. The live-job endpoints need a cluster, but every results, sweeps, and artifact route reads the disk, so an unreachable apiserver must degrade the server rather than prevent it from starting.
    const RESULTS_K8S_INIT_TIMEOUT_SEC_ENV: &str = "AIPERF_RESULTS_K8S_INIT_TIMEOUT_SEC";
    const DEFAULT_RESULTS_K8S_INIT_TIMEOUT_SEC: f64 = 10.0;

    /// `AIPERF_RESULTS_MAX_RETRIES`.
    ///
    /// @env type: i64 (0..=50)
    /// @env default: const
    /// @env description: Max retries when fetching results from controller
    const RESULTS_MAX_RETRIES_ENV: &str = "AIPERF_RESULTS_MAX_RETRIES";
    const DEFAULT_RESULTS_MAX_RETRIES: i64 = 5;

    /// `AIPERF_RESULTS_PHASE_SETTLE_ATTEMPTS`.
    ///
    /// @env type: i64 (0..=20)
    /// @env default: const
    /// @env description: How many times the completion handler re-samples controller progress while a phase reports its requests finished but its records still aggregating. Record aggregation trails the last request by a beat, so a single sample can leave status.phases showing isRecordsComplete=false on a run whose exports are complete. Set 0 to take exactly one sample.
    const RESULTS_PHASE_SETTLE_ATTEMPTS_ENV: &str = "AIPERF_RESULTS_PHASE_SETTLE_ATTEMPTS";
    const DEFAULT_RESULTS_PHASE_SETTLE_ATTEMPTS: i64 = 3;

    /// `AIPERF_RESULTS_PHASE_SETTLE_DELAY_SEC`.
    ///
    /// @env type: f64 (0.1..=30.0)
    /// @env default: const
    /// @env description: Delay between the re-samples controlled by ``PHASE_SETTLE_ATTEMPTS``. The total wait is a hard ceiling on how long completion is delayed for a cosmetic status mirror.
    const RESULTS_PHASE_SETTLE_DELAY_SEC_ENV: &str = "AIPERF_RESULTS_PHASE_SETTLE_DELAY_SEC";
    const DEFAULT_RESULTS_PHASE_SETTLE_DELAY_SEC: f64 = 2.0;

    /// `AIPERF_RESULTS_RETAIN_DAYS`.
    ///
    /// @env type: i64 (0..=36500)
    /// @env default: const
    /// @env description: Age-based retention cap in days. 0 disables age policy. A run is deleted only when BOTH this age cap AND RETAIN_RUNS agree the run is outside the keep window; protect_epoch still wins. The results-server retention-config endpoint reports this number of days. Unset falls back to the default; a non-UTF-8, non-integer, or out-of-range (not 0..=36500) value is a hard error naming the variable.
    pub const RESULTS_RETAIN_DAYS_ENV: &str = "AIPERF_RESULTS_RETAIN_DAYS";
    /// Default age-based retention period; zero disables age retention.
    pub const DEFAULT_RESULTS_RETAIN_DAYS: i64 = 0;

    /// `AIPERF_RESULTS_RETAIN_RUNS`.
    ///
    /// @env type: i64 (1..=10000)
    /// @env default: const
    /// @env description: Max per-run result dirs to keep under <namespace>/<name>/ before retention trimming. Applied after every successful completion; the just-written epoch is always protected from deletion. The results-server retention-config endpoint reports this number. Unset falls back to the default; a non-UTF-8, non-integer, or out-of-range (not 1..=10000) value is a hard error naming the variable.
    pub const RESULTS_RETAIN_RUNS_ENV: &str = "AIPERF_RESULTS_RETAIN_RUNS";
    /// Default number of per-run result directories retained.
    pub const DEFAULT_RESULTS_RETAIN_RUNS: i64 = 10;

    /// `AIPERF_RESULTS_RETRY_BACKOFF_MULTIPLIER`.
    ///
    /// @env type: f64 (1.0..=10.0)
    /// @env default: const
    /// @env description: Multiplicative backoff factor between result-fetch attempts.
    const RESULTS_RETRY_BACKOFF_MULTIPLIER_ENV: &str = "AIPERF_RESULTS_RETRY_BACKOFF_MULTIPLIER";
    const DEFAULT_RESULTS_RETRY_BACKOFF_MULTIPLIER: f64 = 2.0;

    /// `AIPERF_RESULTS_RETRY_DELAY`.
    ///
    /// @env type: f64 (0..=60)
    /// @env default: const
    /// @env description: Seconds between result fetch retries
    const RESULTS_RETRY_DELAY_ENV: &str = "AIPERF_RESULTS_RETRY_DELAY";
    const DEFAULT_RESULTS_RETRY_DELAY: f64 = 2.0;

    /// `AIPERF_RESULTS_RETRY_MAX_DELAY_SECONDS`.
    ///
    /// @env type: f64 (0..=600)
    /// @env default: const
    /// @env description: Maximum backoff delay in seconds between result-fetch attempts.
    const RESULTS_RETRY_MAX_DELAY_SECONDS_ENV: &str = "AIPERF_RESULTS_RETRY_MAX_DELAY_SECONDS";
    const DEFAULT_RESULTS_RETRY_MAX_DELAY_SECONDS: f64 = 30.0;

    /// `AIPERF_RESULTS_SERVER_PORT`.
    ///
    /// @env type: u16 (1..=65535)
    /// @env default: const
    /// @env description: Port exposed by the operator results-server sidecar.
    const RESULTS_SERVER_PORT_ENV: &str = "AIPERF_RESULTS_SERVER_PORT";
    const DEFAULT_RESULTS_SERVER_PORT: i64 = 8081;

    /// `AIPERF_RESULTS_TRANSIENT_FETCH_RETRY_BUDGET_SEC`.
    ///
    /// @env type: f64 (0.0..=600.0)
    /// @env default: const
    /// @env description: Wall-clock budget (seconds, measured from the completion-claim annotation timestamp) within which a transient HTTP fetch failure is treated as retryable so the next monitor tick retries via the orphan-claim recovery path. Past this budget the operator gives up and marks the AIPerfJob Failed with the ResultsFetchFailed condition. The retry gate honors the same 60-second future-skew bound as completion-claim freshness; farther-future claims fall through to ResultsFetchFailed instead of retrying. WHY: sub-second benchmarks can race the controller's post-export shutdown — the marker has been written and key files exist on the controller PVC, but the operator's HTTP fetch hits a connection-refused or empty list as the controller container terminates. Set 0 to disable retries.
    const RESULTS_TRANSIENT_FETCH_RETRY_BUDGET_SEC_ENV: &str =
        "AIPERF_RESULTS_TRANSIENT_FETCH_RETRY_BUDGET_SEC";
    const DEFAULT_RESULTS_TRANSIENT_FETCH_RETRY_BUDGET_SEC: f64 = 60.0;

    /// `AIPERF_RESULTS_TRANSIENT_FETCH_RETRY_DELAY_SEC`.
    ///
    /// @env type: f64 (0.5..=60.0)
    /// @env default: const
    /// @env description: Delay (seconds) applied when retrying a transient results-fetch failure. Each retry runs through the orphan-claim recovery path on the next monitor tick.
    const RESULTS_TRANSIENT_FETCH_RETRY_DELAY_SEC_ENV: &str =
        "AIPERF_RESULTS_TRANSIENT_FETCH_RETRY_DELAY_SEC";
    const DEFAULT_RESULTS_TRANSIENT_FETCH_RETRY_DELAY_SEC: f64 = 5.0;

    /// `AIPERF_RESULTS_TTL_DAYS`.
    ///
    /// @env type: i64 (0..=3650)
    /// @env default: const
    /// @env description: Days before operator-owned results expiry, independent of JobSet TTL (0 disables expiry, not missing-results observation). Durable retention requires persistent results storage.
    const RESULTS_TTL_DAYS_ENV: &str = "AIPERF_RESULTS_TTL_DAYS";
    const DEFAULT_RESULTS_TTL_DAYS: i64 = 30;

    fn results(env: &BTreeMap<String, String>) -> Result<ResultsSettings, ConfigError> {
        let retry_delay = check_range_f64(
            Self::RESULTS_RETRY_DELAY_ENV,
            parse_f64(
                env,
                Self::RESULTS_RETRY_DELAY_ENV,
                Self::DEFAULT_RESULTS_RETRY_DELAY,
            )?,
            Some(0.0),
            Some(60.0),
            "0..=60",
        )?;
        let retry_max_delay_seconds = check_range_f64(
            Self::RESULTS_RETRY_MAX_DELAY_SECONDS_ENV,
            parse_f64(
                env,
                Self::RESULTS_RETRY_MAX_DELAY_SECONDS_ENV,
                Self::DEFAULT_RESULTS_RETRY_MAX_DELAY_SECONDS,
            )?,
            Some(0.0),
            Some(600.0),
            "0..=600",
        )?;
        // A backoff cap below its own initial delay would shrink the first
        // wait instead of bounding it.
        if retry_max_delay_seconds < retry_delay {
            return Err(ConfigError::Inconsistent {
                reason: "AIPERF_RESULTS_RETRY_MAX_DELAY_SECONDS must be >= AIPERF_RESULTS_RETRY_DELAY",
            });
        }
        Ok(ResultsSettings {
            dir: parse_path(env, Self::RESULTS_DIR_ENV, "/data"),
            server_port: u16::try_from(check_range_i64(
                Self::RESULTS_SERVER_PORT_ENV,
                parse_i64(
                    env,
                    Self::RESULTS_SERVER_PORT_ENV,
                    Self::DEFAULT_RESULTS_SERVER_PORT,
                )?,
                Some(1),
                Some(65535),
                "1..=65535",
            )?)
            .map_err(|_| ConfigError::OutOfRange {
                name: Self::RESULTS_SERVER_PORT_ENV,
                constraint: "1..=65535",
            })?,
            k8s_init_timeout_sec: check_positive_f64(
                Self::RESULTS_K8S_INIT_TIMEOUT_SEC_ENV,
                parse_f64(
                    env,
                    Self::RESULTS_K8S_INIT_TIMEOUT_SEC_ENV,
                    Self::DEFAULT_RESULTS_K8S_INIT_TIMEOUT_SEC,
                )?,
                Some(120.0),
                "> 0 and <= 120",
            )?,
            max_retries: check_range_i64(
                Self::RESULTS_MAX_RETRIES_ENV,
                parse_i64(
                    env,
                    Self::RESULTS_MAX_RETRIES_ENV,
                    Self::DEFAULT_RESULTS_MAX_RETRIES,
                )?,
                Some(0),
                Some(50),
                "0..=50",
            )?,
            retry_delay,
            download_timeout_seconds: check_positive_f64(
                Self::RESULTS_DOWNLOAD_TIMEOUT_SECONDS_ENV,
                parse_f64(
                    env,
                    Self::RESULTS_DOWNLOAD_TIMEOUT_SECONDS_ENV,
                    Self::DEFAULT_RESULTS_DOWNLOAD_TIMEOUT_SECONDS,
                )?,
                Some(3600.0),
                "> 0 and <= 3600",
            )?,
            download_max_concurrency: check_range_i64(
                Self::RESULTS_DOWNLOAD_MAX_CONCURRENCY_ENV,
                parse_i64(
                    env,
                    Self::RESULTS_DOWNLOAD_MAX_CONCURRENCY_ENV,
                    Self::DEFAULT_RESULTS_DOWNLOAD_MAX_CONCURRENCY,
                )?,
                Some(1),
                Some(128),
                "1..=128",
            )?,
            retry_max_delay_seconds,
            retry_backoff_multiplier: check_range_f64(
                Self::RESULTS_RETRY_BACKOFF_MULTIPLIER_ENV,
                parse_f64(
                    env,
                    Self::RESULTS_RETRY_BACKOFF_MULTIPLIER_ENV,
                    Self::DEFAULT_RESULTS_RETRY_BACKOFF_MULTIPLIER,
                )?,
                Some(1.0),
                Some(10.0),
                "1.0..=10.0",
            )?,
            cleanup_interval_seconds: check_positive_f64(
                Self::RESULTS_CLEANUP_INTERVAL_SECONDS_ENV,
                parse_f64(
                    env,
                    Self::RESULTS_CLEANUP_INTERVAL_SECONDS_ENV,
                    Self::DEFAULT_RESULTS_CLEANUP_INTERVAL_SECONDS,
                )?,
                Some(604_800.0),
                "> 0 and <= 604800",
            )?,
            cleanup_initial_delay_seconds: check_range_f64(
                Self::RESULTS_CLEANUP_INITIAL_DELAY_SECONDS_ENV,
                parse_f64(
                    env,
                    Self::RESULTS_CLEANUP_INITIAL_DELAY_SECONDS_ENV,
                    Self::DEFAULT_RESULTS_CLEANUP_INITIAL_DELAY_SECONDS,
                )?,
                Some(0.0),
                Some(604_800.0),
                "0..=604800",
            )?,
            cleanup_idle_seconds: check_range_f64(
                Self::RESULTS_CLEANUP_IDLE_SECONDS_ENV,
                parse_f64(
                    env,
                    Self::RESULTS_CLEANUP_IDLE_SECONDS_ENV,
                    Self::DEFAULT_RESULTS_CLEANUP_IDLE_SECONDS,
                )?,
                Some(0.0),
                Some(604_800.0),
                "0..=604800",
            )?,
            gzip_minimum_size_bytes: check_range_i64(
                Self::RESULTS_GZIP_MINIMUM_SIZE_BYTES_ENV,
                parse_i64(
                    env,
                    Self::RESULTS_GZIP_MINIMUM_SIZE_BYTES_ENV,
                    Self::DEFAULT_RESULTS_GZIP_MINIMUM_SIZE_BYTES,
                )?,
                Some(0),
                Some(1_048_576),
                "0..=1048576",
            )?,
            ttl_days: check_range_i64(
                Self::RESULTS_TTL_DAYS_ENV,
                parse_i64(
                    env,
                    Self::RESULTS_TTL_DAYS_ENV,
                    Self::DEFAULT_RESULTS_TTL_DAYS,
                )?,
                Some(0),
                Some(3650),
                "0..=3650",
            )?,
            compress_on_disk: parse_bool(
                env,
                Self::RESULTS_COMPRESS_ON_DISK_ENV,
                Self::DEFAULT_RESULTS_COMPRESS_ON_DISK,
            )?,
            retain_runs: check_range_i64(
                Self::RESULTS_RETAIN_RUNS_ENV,
                parse_i64(
                    env,
                    Self::RESULTS_RETAIN_RUNS_ENV,
                    Self::DEFAULT_RESULTS_RETAIN_RUNS,
                )?,
                Some(1),
                Some(10_000),
                "1..=10000",
            )?,
            retain_days: check_range_i64(
                Self::RESULTS_RETAIN_DAYS_ENV,
                parse_i64(
                    env,
                    Self::RESULTS_RETAIN_DAYS_ENV,
                    Self::DEFAULT_RESULTS_RETAIN_DAYS,
                )?,
                Some(0),
                Some(36_500),
                "0..=36500",
            )?,
            transient_fetch_retry_budget_sec: check_range_f64(
                Self::RESULTS_TRANSIENT_FETCH_RETRY_BUDGET_SEC_ENV,
                parse_f64(
                    env,
                    Self::RESULTS_TRANSIENT_FETCH_RETRY_BUDGET_SEC_ENV,
                    Self::DEFAULT_RESULTS_TRANSIENT_FETCH_RETRY_BUDGET_SEC,
                )?,
                Some(0.0),
                Some(600.0),
                "0.0..=600.0",
            )?,
            transient_fetch_retry_delay_sec: check_range_f64(
                Self::RESULTS_TRANSIENT_FETCH_RETRY_DELAY_SEC_ENV,
                parse_f64(
                    env,
                    Self::RESULTS_TRANSIENT_FETCH_RETRY_DELAY_SEC_ENV,
                    Self::DEFAULT_RESULTS_TRANSIENT_FETCH_RETRY_DELAY_SEC,
                )?,
                Some(0.5),
                Some(60.0),
                "0.5..=60.0",
            )?,
            phase_settle_attempts: check_range_i64(
                Self::RESULTS_PHASE_SETTLE_ATTEMPTS_ENV,
                parse_i64(
                    env,
                    Self::RESULTS_PHASE_SETTLE_ATTEMPTS_ENV,
                    Self::DEFAULT_RESULTS_PHASE_SETTLE_ATTEMPTS,
                )?,
                Some(0),
                Some(20),
                "0..=20",
            )?,
            phase_settle_delay_sec: check_range_f64(
                Self::RESULTS_PHASE_SETTLE_DELAY_SEC_ENV,
                parse_f64(
                    env,
                    Self::RESULTS_PHASE_SETTLE_DELAY_SEC_ENV,
                    Self::DEFAULT_RESULTS_PHASE_SETTLE_DELAY_SEC,
                )?,
                Some(0.1),
                Some(30.0),
                "0.1..=30.0",
            )?,
        })
    }

    /// `AIPERF_OPERATOR_PROGRESS_BACKOFF_MULTIPLIER`.
    ///
    /// @env type: f64 (1.0..=10.0)
    /// @env default: const
    /// @env description: Multiplicative backoff factor between progress-API retries.
    const OPERATOR_PROGRESS_BACKOFF_MULTIPLIER_ENV: &str =
        "AIPERF_OPERATOR_PROGRESS_BACKOFF_MULTIPLIER";
    const DEFAULT_OPERATOR_PROGRESS_BACKOFF_MULTIPLIER: f64 = 2.0;

    /// `AIPERF_OPERATOR_PROGRESS_INITIAL_BACKOFF_SEC`.
    ///
    /// @env type: f64 (<= 60 and > 0)
    /// @env default: const
    /// @env description: Initial backoff (seconds) between progress-API retries.
    const OPERATOR_PROGRESS_INITIAL_BACKOFF_SEC_ENV: &str =
        "AIPERF_OPERATOR_PROGRESS_INITIAL_BACKOFF_SEC";
    const DEFAULT_OPERATOR_PROGRESS_INITIAL_BACKOFF_SEC: f64 = 0.5;

    /// `AIPERF_OPERATOR_PROGRESS_MAX_RETRIES`.
    ///
    /// @env type: i64 (0..=20)
    /// @env default: const
    /// @env description: Max retry attempts on transient progress-API failures.
    const OPERATOR_PROGRESS_MAX_RETRIES_ENV: &str = "AIPERF_OPERATOR_PROGRESS_MAX_RETRIES";
    const DEFAULT_OPERATOR_PROGRESS_MAX_RETRIES: i64 = 3;

    /// `AIPERF_OPERATOR_PROGRESS_REQUEST_TIMEOUT_SECONDS`.
    ///
    /// @env type: f64 (<= 300 and > 0)
    /// @env default: const
    /// @env description: Total timeout in seconds for an ordinary progress-API request.
    const OPERATOR_PROGRESS_REQUEST_TIMEOUT_SECONDS_ENV: &str =
        "AIPERF_OPERATOR_PROGRESS_REQUEST_TIMEOUT_SECONDS";
    const DEFAULT_OPERATOR_PROGRESS_REQUEST_TIMEOUT_SECONDS: f64 = 10.0;

    fn progress(env: &BTreeMap<String, String>) -> Result<ProgressSettings, ConfigError> {
        Ok(ProgressSettings {
            max_retries: check_range_i64(
                Self::OPERATOR_PROGRESS_MAX_RETRIES_ENV,
                parse_i64(
                    env,
                    Self::OPERATOR_PROGRESS_MAX_RETRIES_ENV,
                    Self::DEFAULT_OPERATOR_PROGRESS_MAX_RETRIES,
                )?,
                Some(0),
                Some(20),
                "0..=20",
            )?,
            request_timeout_seconds: check_positive_f64(
                Self::OPERATOR_PROGRESS_REQUEST_TIMEOUT_SECONDS_ENV,
                parse_f64(
                    env,
                    Self::OPERATOR_PROGRESS_REQUEST_TIMEOUT_SECONDS_ENV,
                    Self::DEFAULT_OPERATOR_PROGRESS_REQUEST_TIMEOUT_SECONDS,
                )?,
                Some(300.0),
                "> 0 and <= 300",
            )?,
            initial_backoff_sec: check_positive_f64(
                Self::OPERATOR_PROGRESS_INITIAL_BACKOFF_SEC_ENV,
                parse_f64(
                    env,
                    Self::OPERATOR_PROGRESS_INITIAL_BACKOFF_SEC_ENV,
                    Self::DEFAULT_OPERATOR_PROGRESS_INITIAL_BACKOFF_SEC,
                )?,
                Some(60.0),
                "> 0 and <= 60",
            )?,
            backoff_multiplier: check_range_f64(
                Self::OPERATOR_PROGRESS_BACKOFF_MULTIPLIER_ENV,
                parse_f64(
                    env,
                    Self::OPERATOR_PROGRESS_BACKOFF_MULTIPLIER_ENV,
                    Self::DEFAULT_OPERATOR_PROGRESS_BACKOFF_MULTIPLIER,
                )?,
                Some(1.0),
                Some(10.0),
                "1.0..=10.0",
            )?,
        })
    }

    /// `AIPERF_OPERATOR_RECONCILE_CONFLICT_RETRY_DELAY_SECONDS`.
    ///
    /// @env type: f64 (0..=300)
    /// @env default: const
    /// @env description: Delay before rebasing status after an optimistic-write conflict.
    const OPERATOR_RECONCILE_CONFLICT_RETRY_DELAY_SECONDS_ENV: &str =
        "AIPERF_OPERATOR_RECONCILE_CONFLICT_RETRY_DELAY_SECONDS";
    const DEFAULT_OPERATOR_RECONCILE_CONFLICT_RETRY_DELAY_SECONDS: f64 = 1.0;

    /// `AIPERF_OPERATOR_RECONCILE_CREATE_HARVEST_RETRY_DELAY_SECONDS`.
    ///
    /// @env type: f64 (0..=600)
    /// @env default: const
    /// @env description: Delay before retrying resource creation or sweep-result harvest.
    const OPERATOR_RECONCILE_CREATE_HARVEST_RETRY_DELAY_SECONDS_ENV: &str =
        "AIPERF_OPERATOR_RECONCILE_CREATE_HARVEST_RETRY_DELAY_SECONDS";
    const DEFAULT_OPERATOR_RECONCILE_CREATE_HARVEST_RETRY_DELAY_SECONDS: f64 = 30.0;

    /// `AIPERF_OPERATOR_RECONCILE_EVENT_RETRY_DELAY_SECONDS`.
    ///
    /// @env type: f64 (0..=300)
    /// @env default: const
    /// @env description: Delay before retrying a watch-event read or status write.
    const OPERATOR_RECONCILE_EVENT_RETRY_DELAY_SECONDS_ENV: &str =
        "AIPERF_OPERATOR_RECONCILE_EVENT_RETRY_DELAY_SECONDS";
    const DEFAULT_OPERATOR_RECONCILE_EVENT_RETRY_DELAY_SECONDS: f64 = 5.0;

    /// `AIPERF_OPERATOR_RECONCILE_PERSISTENCE_RETRY_DELAY_SECONDS`.
    ///
    /// @env type: f64 (0..=300)
    /// @env default: const
    /// @env description: Delay before retrying transient monitor or durable-state failures.
    const OPERATOR_RECONCILE_PERSISTENCE_RETRY_DELAY_SECONDS_ENV: &str =
        "AIPERF_OPERATOR_RECONCILE_PERSISTENCE_RETRY_DELAY_SECONDS";
    const DEFAULT_OPERATOR_RECONCILE_PERSISTENCE_RETRY_DELAY_SECONDS: f64 = 10.0;

    /// `AIPERF_OPERATOR_RECONCILE_STATE_RETRY_DELAY_SECONDS`.
    ///
    /// @env type: f64 (0..=300)
    /// @env default: const
    /// @env description: Delay before retrying identity-fenced state reconciliation.
    const OPERATOR_RECONCILE_STATE_RETRY_DELAY_SECONDS_ENV: &str =
        "AIPERF_OPERATOR_RECONCILE_STATE_RETRY_DELAY_SECONDS";
    const DEFAULT_OPERATOR_RECONCILE_STATE_RETRY_DELAY_SECONDS: f64 = 15.0;

    /// `AIPERF_OPERATOR_RECONCILE_SWEEP_HARVEST_MAX_STAGNANT_ATTEMPTS`.
    ///
    /// @env type: i64 (1..=1000)
    /// @env default: const
    /// @env description: Consecutive sweep-harvest attempts without durable progress before the operator records a terminal HarvestStalled condition. The budget counts stagnation, not failures: an attempt that lands additional result files resets it.
    const OPERATOR_RECONCILE_SWEEP_HARVEST_MAX_STAGNANT_ATTEMPTS_ENV: &str =
        "AIPERF_OPERATOR_RECONCILE_SWEEP_HARVEST_MAX_STAGNANT_ATTEMPTS";
    const DEFAULT_OPERATOR_RECONCILE_SWEEP_HARVEST_MAX_STAGNANT_ATTEMPTS: i64 = 20;

    /// `AIPERF_OPERATOR_RECONCILE_TTL_DELETE_RETRY_DELAY_SECONDS`.
    ///
    /// @env type: f64 (0..=3600)
    /// @env default: const
    /// @env description: Delay before retrying an expired AIPerfSweep deletion.
    const OPERATOR_RECONCILE_TTL_DELETE_RETRY_DELAY_SECONDS_ENV: &str =
        "AIPERF_OPERATOR_RECONCILE_TTL_DELETE_RETRY_DELAY_SECONDS";
    const DEFAULT_OPERATOR_RECONCILE_TTL_DELETE_RETRY_DELAY_SECONDS: f64 = 60.0;

    fn reconcile(env: &BTreeMap<String, String>) -> Result<ReconcileSettings, ConfigError> {
        Ok(ReconcileSettings {
            conflict_retry_delay_seconds: check_range_f64(
                Self::OPERATOR_RECONCILE_CONFLICT_RETRY_DELAY_SECONDS_ENV,
                parse_f64(
                    env,
                    Self::OPERATOR_RECONCILE_CONFLICT_RETRY_DELAY_SECONDS_ENV,
                    Self::DEFAULT_OPERATOR_RECONCILE_CONFLICT_RETRY_DELAY_SECONDS,
                )?,
                Some(0.0),
                Some(300.0),
                "0..=300",
            )?,
            event_retry_delay_seconds: check_range_f64(
                Self::OPERATOR_RECONCILE_EVENT_RETRY_DELAY_SECONDS_ENV,
                parse_f64(
                    env,
                    Self::OPERATOR_RECONCILE_EVENT_RETRY_DELAY_SECONDS_ENV,
                    Self::DEFAULT_OPERATOR_RECONCILE_EVENT_RETRY_DELAY_SECONDS,
                )?,
                Some(0.0),
                Some(300.0),
                "0..=300",
            )?,
            persistence_retry_delay_seconds: check_range_f64(
                Self::OPERATOR_RECONCILE_PERSISTENCE_RETRY_DELAY_SECONDS_ENV,
                parse_f64(
                    env,
                    Self::OPERATOR_RECONCILE_PERSISTENCE_RETRY_DELAY_SECONDS_ENV,
                    Self::DEFAULT_OPERATOR_RECONCILE_PERSISTENCE_RETRY_DELAY_SECONDS,
                )?,
                Some(0.0),
                Some(300.0),
                "0..=300",
            )?,
            state_retry_delay_seconds: check_range_f64(
                Self::OPERATOR_RECONCILE_STATE_RETRY_DELAY_SECONDS_ENV,
                parse_f64(
                    env,
                    Self::OPERATOR_RECONCILE_STATE_RETRY_DELAY_SECONDS_ENV,
                    Self::DEFAULT_OPERATOR_RECONCILE_STATE_RETRY_DELAY_SECONDS,
                )?,
                Some(0.0),
                Some(300.0),
                "0..=300",
            )?,
            create_harvest_retry_delay_seconds: check_range_f64(
                Self::OPERATOR_RECONCILE_CREATE_HARVEST_RETRY_DELAY_SECONDS_ENV,
                parse_f64(
                    env,
                    Self::OPERATOR_RECONCILE_CREATE_HARVEST_RETRY_DELAY_SECONDS_ENV,
                    Self::DEFAULT_OPERATOR_RECONCILE_CREATE_HARVEST_RETRY_DELAY_SECONDS,
                )?,
                Some(0.0),
                Some(600.0),
                "0..=600",
            )?,
            ttl_delete_retry_delay_seconds: check_range_f64(
                Self::OPERATOR_RECONCILE_TTL_DELETE_RETRY_DELAY_SECONDS_ENV,
                parse_f64(
                    env,
                    Self::OPERATOR_RECONCILE_TTL_DELETE_RETRY_DELAY_SECONDS_ENV,
                    Self::DEFAULT_OPERATOR_RECONCILE_TTL_DELETE_RETRY_DELAY_SECONDS,
                )?,
                Some(0.0),
                Some(3600.0),
                "0..=3600",
            )?,
            sweep_harvest_max_stagnant_attempts: check_range_i64(
                Self::OPERATOR_RECONCILE_SWEEP_HARVEST_MAX_STAGNANT_ATTEMPTS_ENV,
                parse_i64(
                    env,
                    Self::OPERATOR_RECONCILE_SWEEP_HARVEST_MAX_STAGNANT_ATTEMPTS_ENV,
                    Self::DEFAULT_OPERATOR_RECONCILE_SWEEP_HARVEST_MAX_STAGNANT_ATTEMPTS,
                )?,
                Some(1),
                Some(1000),
                "1..=1000",
            )?,
        })
    }

    /// `AIPERF_OPERATOR_BASE_URL`.
    ///
    /// @env type: string
    /// @env default: http://aiperf-operator.aiperf-system:8081
    /// @env description: Base URL (no trailing slash) for the operator's HTTP API. All ``/api/v1/*`` routers — jobs, sweeps, results, config, admin, analytics, dashboard_proxy — are served by the ``results-server`` container on this port; the operator container exposes only ``/healthz`` + ``/metrics`` on port 8080. Stamped onto ``AIPerfSweep.status.apiUrl`` and ``AIPerfSweep.status.runsTruncated.fetchURL`` so external clients can fetch per-sweep summaries; also consumed by the sweep-controller's per-child summary fallback. Override via ``AIPERF_OPERATOR_BASE_URL`` when the operator's Service+Namespace differ from the Helm chart defaults (e.g. a non-default ``Release.Name`` or an alternate namespace).
    pub const OPERATOR_BASE_URL_ENV: &str = "AIPERF_OPERATOR_BASE_URL";

    fn service(env: &BTreeMap<String, String>) -> OperatorServiceSettings {
        OperatorServiceSettings {
            base_url: parse_string(
                env,
                Self::OPERATOR_BASE_URL_ENV,
                &format!("http://aiperf-operator.{DEFAULT_OPERATOR_NAMESPACE}:8081"),
            ),
        }
    }

    /// `AIPERF_DASHBOARD_PORT`.
    ///
    /// @env type: u16 (0..=65535)
    /// @env default: const
    /// @env description: Pod-local HTTP port the dashboard sidecar listens on; 0 means the sidecar is absent. The operator fires fire-and-forget refresh POSTs at it after a benchmark completion claim, and the results-server reverse-proxies /dashboard/* to it. Unset, non-Unicode, or explicitly 0 disable the proxy (503 Service Unavailable); a present, Unicode, but unparseable value maps to 502 Bad Gateway naming the variable.
    pub const DASHBOARD_PORT_ENV: &str = "AIPERF_DASHBOARD_PORT";
    /// Default dashboard port; zero disables the sidecar proxy.
    pub const DEFAULT_DASHBOARD_PORT: i64 = 0;

    /// `AIPERF_DASHBOARD_PROXY_ENABLED`.
    ///
    /// @env type: bool
    /// @env default: const
    /// @env description: Enables the dashboard proxy and features-config flag: results-server forwards /dashboard/* to the sidecar at localhost:PORT and the SPA shows the 'Plots ↗' top-nav entry. When false, /dashboard/* returns 503 and the link is hidden. Set independently from PORT so a misconfigured chart fails closed. Accepts 1/true/t/yes/y/on and 0/false/f/no/n/off, case-insensitive without trimming. Unset defaults false; invalid or non-Unicode values fail results-server startup.
    pub const DASHBOARD_PROXY_ENABLED_ENV: &str = "AIPERF_DASHBOARD_PROXY_ENABLED";
    /// Default dashboard proxy enablement.
    pub const DEFAULT_DASHBOARD_PROXY_ENABLED: bool = false;

    /// `AIPERF_DASHBOARD_PROXY_MAX_BODY_BYTES`.
    ///
    /// @env type: i64 (1024..=4294967296)
    /// @env default: const
    /// @env description: Maximum request-body size in bytes the results-server will buffer before forwarding it to the dashboard sidecar. Requests larger than this are rejected with HTTP 413 without contacting the sidecar. The proxy has to buffer the body to re-frame it for the upstream request, so an unbounded POST would be resident in the results-server sidecar's memory all at once. Dashboard traffic is SPA fetches and small refresh POSTs, so 32 MiB is far above any legitimate request; raise it via AIPERF_DASHBOARD_PROXY_MAX_BODY_BYTES if a future dashboard route accepts genuinely large uploads.
    pub const DASHBOARD_PROXY_MAX_BODY_BYTES_ENV: &str = "AIPERF_DASHBOARD_PROXY_MAX_BODY_BYTES";
    /// Default maximum dashboard proxy request body size in bytes.
    pub const DEFAULT_DASHBOARD_PROXY_MAX_BODY_BYTES: i64 = 33554432;

    fn dashboard(env: &BTreeMap<String, String>) -> Result<DashboardSettings, ConfigError> {
        Ok(DashboardSettings {
            port: u16::try_from(check_range_i64(
                Self::DASHBOARD_PORT_ENV,
                parse_i64(env, Self::DASHBOARD_PORT_ENV, Self::DEFAULT_DASHBOARD_PORT)?,
                Some(0),
                Some(65535),
                "0..=65535",
            )?)
            .map_err(|_| ConfigError::OutOfRange {
                name: Self::DASHBOARD_PORT_ENV,
                constraint: "0..=65535",
            })?,
            proxy_enabled: parse_bool(
                env,
                Self::DASHBOARD_PROXY_ENABLED_ENV,
                Self::DEFAULT_DASHBOARD_PROXY_ENABLED,
            )?,
            proxy_max_body_bytes: check_range_i64(
                Self::DASHBOARD_PROXY_MAX_BODY_BYTES_ENV,
                parse_i64(
                    env,
                    Self::DASHBOARD_PROXY_MAX_BODY_BYTES_ENV,
                    Self::DEFAULT_DASHBOARD_PROXY_MAX_BODY_BYTES,
                )?,
                Some(1024),
                Some(4_294_967_296),
                "1024..=4294967296",
            )?,
        })
    }

    /// `AIPERF_ADMISSION_WEBHOOK_CERT_FILE`.
    ///
    /// @env type: string
    /// @env default: null
    /// @env description: Path to the webhook server's TLS certificate (PEM), mounted from the chart-managed Secret (self-signed or cert-manager). Required when ENABLED is true.
    const ADMISSION_WEBHOOK_CERT_FILE_ENV: &str = "AIPERF_ADMISSION_WEBHOOK_CERT_FILE";

    /// `AIPERF_ADMISSION_WEBHOOK_ENABLED`.
    ///
    /// @env type: bool
    /// @env default: const
    /// @env description: Registers the validating webhook handlers and starts the in-process webhook server when true. Must stay false unless CERT_FILE/KEY_FILE are also set: the operator has no self-signed certificate generation, so a missing pair fails closed at startup.
    const ADMISSION_WEBHOOK_ENABLED_ENV: &str = "AIPERF_ADMISSION_WEBHOOK_ENABLED";
    const DEFAULT_ADMISSION_WEBHOOK_ENABLED: bool = false;

    /// `AIPERF_ADMISSION_WEBHOOK_FILE_CHECK_INTERVAL_SECONDS`.
    ///
    /// @env type: f64 (> 0 and finite)
    /// @env default: const
    /// @env description: Seconds between modification checks of the mounted TLS certificate and key files. A changed pair is reloaded without restarting the operator.
    const ADMISSION_WEBHOOK_FILE_CHECK_INTERVAL_SECONDS_ENV: &str =
        "AIPERF_ADMISSION_WEBHOOK_FILE_CHECK_INTERVAL_SECONDS";
    const DEFAULT_ADMISSION_WEBHOOK_FILE_CHECK_INTERVAL_SECONDS: f64 = 60.0;

    /// `AIPERF_ADMISSION_WEBHOOK_KEY_FILE`.
    ///
    /// @env type: string
    /// @env default: null
    /// @env description: Path to the webhook server's TLS private key (PEM), mounted alongside CERT_FILE. Required when ENABLED is true.
    const ADMISSION_WEBHOOK_KEY_FILE_ENV: &str = "AIPERF_ADMISSION_WEBHOOK_KEY_FILE";

    /// `AIPERF_ADMISSION_WEBHOOK_PORT`.
    ///
    /// @env type: u16 (1..=65535)
    /// @env default: const
    /// @env description: Pod-local HTTPS port the admission webhook server binds.
    const ADMISSION_WEBHOOK_PORT_ENV: &str = "AIPERF_ADMISSION_WEBHOOK_PORT";
    const DEFAULT_ADMISSION_WEBHOOK_PORT: i64 = 8443;

    /// `AIPERF_ADMISSION_WEBHOOK_VALIDATE_TIMEOUT_SECONDS`.
    ///
    /// @env type: f64 (<= 25.0 and > 0)
    /// @env default: const
    /// @env description: Bound on one native --kube-validate-job/--kube-validate-sweep subprocess call. Kept well under the apiserver's webhook timeoutSeconds (chart default 10s) so a hung subprocess is killed before the apiserver gives up and resolves the object through failurePolicy.
    const ADMISSION_WEBHOOK_VALIDATE_TIMEOUT_SECONDS_ENV: &str =
        "AIPERF_ADMISSION_WEBHOOK_VALIDATE_TIMEOUT_SECONDS";
    const DEFAULT_ADMISSION_WEBHOOK_VALIDATE_TIMEOUT_SECONDS: f64 = 5.0;

    /// `AIPERF_ADMISSION_WEBHOOK_FAILURE_POLICY`.
    ///
    /// @env type: `Ignore` | `Fail`
    /// @env default: Ignore
    /// @env description: How a webhook-side infrastructure failure (validator timeout, crash, or out-of-contract answer) resolves into an AdmissionReview verdict. `Ignore` (the default) fails open so an outage of this opt-in feature never blocks unrelated submissions; `Fail` fails closed with a fixed denial so the apiserver's failurePolicy: Fail actually rejects. Must match the chart's admissionWebhook.failurePolicy, which the ValidatingWebhookConfiguration renders verbatim; the create handler stays the authoritative gate either way.
    const ADMISSION_WEBHOOK_FAILURE_POLICY_ENV: &str = "AIPERF_ADMISSION_WEBHOOK_FAILURE_POLICY";

    fn admission(env: &BTreeMap<String, String>) -> Result<AdmissionSettings, ConfigError> {
        Ok(AdmissionSettings {
            enabled: parse_bool(
                env,
                Self::ADMISSION_WEBHOOK_ENABLED_ENV,
                Self::DEFAULT_ADMISSION_WEBHOOK_ENABLED,
            )?,
            port: u16::try_from(check_range_i64(
                Self::ADMISSION_WEBHOOK_PORT_ENV,
                parse_i64(
                    env,
                    Self::ADMISSION_WEBHOOK_PORT_ENV,
                    Self::DEFAULT_ADMISSION_WEBHOOK_PORT,
                )?,
                Some(1),
                Some(65535),
                "1..=65535",
            )?)
            .map_err(|_| ConfigError::OutOfRange {
                name: Self::ADMISSION_WEBHOOK_PORT_ENV,
                constraint: "1..=65535",
            })?,
            cert_file: raw(env, Self::ADMISSION_WEBHOOK_CERT_FILE_ENV).map(python_path),
            key_file: raw(env, Self::ADMISSION_WEBHOOK_KEY_FILE_ENV).map(python_path),
            file_check_interval_seconds: check_positive_f64(
                Self::ADMISSION_WEBHOOK_FILE_CHECK_INTERVAL_SECONDS_ENV,
                parse_f64(
                    env,
                    Self::ADMISSION_WEBHOOK_FILE_CHECK_INTERVAL_SECONDS_ENV,
                    Self::DEFAULT_ADMISSION_WEBHOOK_FILE_CHECK_INTERVAL_SECONDS,
                )?,
                Some(f64::MAX),
                "> 0 and finite",
            )?,
            validate_timeout_seconds: check_positive_f64(
                Self::ADMISSION_WEBHOOK_VALIDATE_TIMEOUT_SECONDS_ENV,
                parse_f64(
                    env,
                    Self::ADMISSION_WEBHOOK_VALIDATE_TIMEOUT_SECONDS_ENV,
                    Self::DEFAULT_ADMISSION_WEBHOOK_VALIDATE_TIMEOUT_SECONDS,
                )?,
                Some(25.0),
                "> 0 and <= 25.0",
            )?,
            failure_policy: match raw(env, Self::ADMISSION_WEBHOOK_FAILURE_POLICY_ENV) {
                None => AdmissionFailurePolicy::Ignore,
                Some(text) => {
                    AdmissionFailurePolicy::parse(text).ok_or(ConfigError::InvalidType {
                        name: Self::ADMISSION_WEBHOOK_FAILURE_POLICY_ENV,
                        expected: "`Ignore` or `Fail`",
                    })?
                }
            },
        })
    }

    /// `AIPERF_OPERATOR_EVAL_SLOT_REGISTRY`.
    ///
    /// @env type: JSON list of eval slot admissions
    /// @env default: null
    /// @env description: Administrator-approved control-namespace/descriptor-name and submission-namespace bindings, projected from Helm eval.slots. An unset or null registry admits no detached eval allocations.
    const OPERATOR_EVAL_SLOT_REGISTRY_ENV: &str = "AIPERF_OPERATOR_EVAL_SLOT_REGISTRY";

    fn eval(env: &BTreeMap<String, String>) -> Result<EvalSettings, ConfigError> {
        let Some(text) = raw(env, Self::OPERATOR_EVAL_SLOT_REGISTRY_ENV) else {
            return Ok(EvalSettings {
                slot_registry: Vec::new(),
            });
        };
        // pydantic-settings JSON-decodes complex fields: an empty or
        // whitespace-only string is a decode failure (`SettingsError` at
        // startup), while a JSON `null` reads as the field's default — an
        // empty registry.
        if text.trim().is_empty() {
            return Err(ConfigError::InvalidType {
                name: Self::OPERATOR_EVAL_SLOT_REGISTRY_ENV,
                expected: "JSON list of eval slot admissions",
            });
        }
        if text.trim() == "null" {
            return Ok(EvalSettings {
                slot_registry: Vec::new(),
            });
        }
        let slots: Vec<EvalSlotAdmissionWire> =
            serde_json::from_str(text).map_err(|_| ConfigError::InvalidType {
                name: Self::OPERATOR_EVAL_SLOT_REGISTRY_ENV,
                expected: "JSON list of eval slot admissions",
            })?;
        // Admission runs per entry rather than through the list's own
        // `Deserialize`, so a refused slot reports its own rule instead of
        // being flattened into the generic decode error.
        let slots: Vec<EvalSlotAdmission> = slots
            .into_iter()
            .map(EvalSlotAdmission::try_from)
            .collect::<Result<_, _>>()?;
        // Two slots sharing a control namespace would make slot authority
        // ambiguous; the Python validator refuses the same shape.
        let mut seen: Vec<&str> = Vec::with_capacity(slots.len());
        for slot in &slots {
            if seen.contains(&slot.control_namespace.as_str()) {
                return Err(ConfigError::Inconsistent {
                    reason: "AIPERF_OPERATOR_EVAL_SLOT_REGISTRY control namespaces must be unique",
                });
            }
            seen.push(&slot.control_namespace);
        }
        Ok(EvalSettings {
            slot_registry: slots,
        })
    }

    fn watchdog(env: &BTreeMap<String, String>) -> Result<WatchdogSettings, ConfigError> {
        Ok(WatchdogSettings {
            pending_threshold_seconds: check_range_f64(
                crate::client::watchdog::WATCHDOG_PENDING_THRESHOLD_ENV,
                parse_f64(
                    env,
                    crate::client::watchdog::WATCHDOG_PENDING_THRESHOLD_ENV,
                    crate::client::watchdog::DEFAULT_WATCHDOG_PENDING_THRESHOLD,
                )?,
                Some(1.0),
                Some(3600.0),
                "1..=3600",
            )?,
            pending_critical_threshold_seconds: check_range_f64(
                crate::client::watchdog::WATCHDOG_PENDING_CRITICAL_THRESHOLD_ENV,
                parse_f64(
                    env,
                    crate::client::watchdog::WATCHDOG_PENDING_CRITICAL_THRESHOLD_ENV,
                    crate::client::watchdog::DEFAULT_WATCHDOG_PENDING_CRITICAL_THRESHOLD,
                )?,
                Some(1.0),
                Some(3600.0),
                "1..=3600",
            )?,
            crashloop_restart_threshold: check_range_i64(
                crate::client::watchdog::WATCHDOG_CRASHLOOP_RESTART_THRESHOLD_ENV,
                parse_i64(
                    env,
                    crate::client::watchdog::WATCHDOG_CRASHLOOP_RESTART_THRESHOLD_ENV,
                    crate::client::watchdog::DEFAULT_WATCHDOG_CRASHLOOP_RESTART_THRESHOLD,
                )?,
                Some(1),
                Some(100),
                "1..=100",
            )?,
        })
    }

    /// `AIPERF_K8S_CONTROLLER_HEARTBEAT_EXPIRY_SECONDS`.
    ///
    /// @env type: f64 (> 0 and <= 3600)
    /// @env default: const
    /// @env description: Age at which the controller's last heartbeat is treated as stale. Must be at least twice AIPERF_K8S_CONTROLLER_HEARTBEAT_INTERVAL_SECONDS.
    const K8S_CONTROLLER_HEARTBEAT_EXPIRY_SECONDS_ENV: &str =
        "AIPERF_K8S_CONTROLLER_HEARTBEAT_EXPIRY_SECONDS";
    const DEFAULT_K8S_CONTROLLER_HEARTBEAT_EXPIRY_SECONDS: f64 = 30.0;

    /// `AIPERF_K8S_CONTROLLER_HEARTBEAT_INTERVAL_SECONDS`.
    ///
    /// @env type: f64 (> 0 and <= 600)
    /// @env default: const
    /// @env description: Seconds between controller heartbeat writes while a benchmark is executing.
    const K8S_CONTROLLER_HEARTBEAT_INTERVAL_SECONDS_ENV: &str =
        "AIPERF_K8S_CONTROLLER_HEARTBEAT_INTERVAL_SECONDS";
    const DEFAULT_K8S_CONTROLLER_HEARTBEAT_INTERVAL_SECONDS: f64 = 10.0;

    fn controller_heartbeat(
        env: &BTreeMap<String, String>,
    ) -> Result<ControllerHeartbeatSettings, ConfigError> {
        let settings = ControllerHeartbeatSettings {
            interval_seconds: check_positive_f64(
                Self::K8S_CONTROLLER_HEARTBEAT_INTERVAL_SECONDS_ENV,
                parse_f64(
                    env,
                    Self::K8S_CONTROLLER_HEARTBEAT_INTERVAL_SECONDS_ENV,
                    Self::DEFAULT_K8S_CONTROLLER_HEARTBEAT_INTERVAL_SECONDS,
                )?,
                Some(600.0),
                "> 0 and <= 600",
            )?,
            expiry_seconds: check_positive_f64(
                Self::K8S_CONTROLLER_HEARTBEAT_EXPIRY_SECONDS_ENV,
                parse_f64(
                    env,
                    Self::K8S_CONTROLLER_HEARTBEAT_EXPIRY_SECONDS_ENV,
                    Self::DEFAULT_K8S_CONTROLLER_HEARTBEAT_EXPIRY_SECONDS,
                )?,
                Some(3600.0),
                "> 0 and <= 3600",
            )?,
        };
        if settings.expiry_seconds < 2.0 * settings.interval_seconds {
            return Err(ConfigError::Inconsistent {
                reason: "AIPERF_K8S_CONTROLLER_HEARTBEAT_EXPIRY_SECONDS must be at least \
                         twice AIPERF_K8S_CONTROLLER_HEARTBEAT_INTERVAL_SECONDS",
            });
        }
        Ok(settings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect()
    }

    struct DocumentedRead {
        constant: String,
        name: String,
        default: Option<String>,
    }

    fn annotation_text(raw: &str) -> String {
        if raw.starts_with('"') {
            serde_json::from_str(raw).expect("quoted annotation value")
        } else {
            serde_json::from_str(&format!("\"{raw}\"")).expect("escaped annotation value")
        }
    }

    fn literal_constant(source: &str, identifier: &str) -> String {
        let marker = format!("const {identifier}: &str =");
        let lines: Vec<_> = source.lines().collect();
        let (index, declaration) = lines
            .iter()
            .enumerate()
            .find(|(_, line)| line.contains(&marker))
            .unwrap_or_else(|| panic!("documented constant {identifier} exists"));
        let literal = declaration.split_once(" = ").map_or_else(
            || {
                assert!(
                    declaration.trim_end().ends_with('='),
                    "multiline literal constant assignment"
                );
                lines[index + 1].trim()
            },
            |(_, literal)| literal,
        );
        annotation_text(
            literal
                .strip_suffix(';')
                .expect("literal constant terminator"),
        )
    }

    fn adjacent_default(lines: &[&str], mut index: usize) -> String {
        while lines[index].trim().is_empty() || lines[index].trim_start().starts_with("///") {
            index += 1;
        }
        let declaration = lines[index].trim();
        assert!(
            declaration.contains("const DEFAULT_"),
            "default: const is followed by a DEFAULT_ constant"
        );
        let literal = declaration
            .split_once(" = ")
            .expect("single-line default constant")
            .1
            .strip_suffix(';')
            .expect("default constant terminator");
        if literal.starts_with('"') {
            annotation_text(literal)
        } else {
            literal.replace('_', "")
        }
    }

    fn documented_reads_from(source: &str) -> Vec<DocumentedRead> {
        let lines: Vec<_> = source.lines().collect();
        let mut records = Vec::new();
        let mut index = 0;
        while index < lines.len() {
            if !lines[index].trim_start().starts_with("/// @env type: ") {
                index += 1;
                continue;
            }
            let default = lines[index + 1]
                .trim()
                .strip_prefix("/// @env default: ")
                .expect("default follows type");
            assert!(
                lines[index + 2]
                    .trim()
                    .starts_with("/// @env description: "),
                "description follows default"
            );
            let declaration = lines[index + 3].trim();
            let mut tokens = declaration.split_whitespace();
            let constant = tokens
                .by_ref()
                .find(|token| *token == "const")
                .and_then(|_| tokens.next())
                .and_then(|identifier| identifier.strip_suffix(':'))
                .expect("constant identifier")
                .to_owned();
            let (name, advance) = if declaration.ends_with('=') {
                let initializer = lines[index + 4].trim();
                assert!(initializer.starts_with('"'), "literal name constant");
                (literal_constant(source, &constant), 5)
            } else {
                (literal_constant(source, &constant), 4)
            };
            let default = match default {
                "const" => Some(adjacent_default(&lines, index + advance)),
                "null" => None,
                prose if prose.starts_with("same as ") => None,
                literal => Some(annotation_text(literal)),
            };
            records.push(DocumentedRead {
                constant,
                name,
                default,
            });
            index += advance;
        }
        records
    }

    fn documented_reads() -> Vec<DocumentedRead> {
        let source = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/operator/config.rs"
        ));
        let watchdog_source = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/client/watchdog.rs"
        ));
        let mut records = documented_reads_from(source);
        records.extend(
            documented_reads_from(watchdog_source)
                .into_iter()
                .filter(|record| {
                    matches!(
                        record.constant.as_str(),
                        "WATCHDOG_PENDING_THRESHOLD_ENV"
                            | "WATCHDOG_PENDING_CRITICAL_THRESHOLD_ENV"
                            | "WATCHDOG_CRASHLOOP_RESTART_THRESHOLD_ENV"
                    )
                }),
        );
        assert_eq!(records.len(), 79, "every operator record is parsed");
        records
    }

    #[test]
    fn documented_reads_distinguish_multiline_literals_and_adjacent_defaults() {
        let records = documented_reads();
        for (constant, expected_name) in [
            (
                "ADMISSION_WEBHOOK_FILE_CHECK_INTERVAL_SECONDS_ENV",
                "AIPERF_ADMISSION_WEBHOOK_FILE_CHECK_INTERVAL_SECONDS",
            ),
            (
                "WATCHDOG_PENDING_THRESHOLD_ENV",
                "AIPERF_K8S_WATCHDOG_PENDING_THRESHOLD_SECONDS",
            ),
            (
                "WATCHDOG_PENDING_CRITICAL_THRESHOLD_ENV",
                "AIPERF_K8S_WATCHDOG_PENDING_CRITICAL_THRESHOLD_SECONDS",
            ),
            (
                "WATCHDOG_CRASHLOOP_RESTART_THRESHOLD_ENV",
                "AIPERF_K8S_WATCHDOG_CRASHLOOP_RESTART_THRESHOLD",
            ),
        ] {
            let record = records
                .iter()
                .find(|record| record.constant.as_str() == constant)
                .unwrap_or_else(|| panic!("{constant} has a documentation record"));
            assert_eq!(record.name, expected_name, "{constant} resolves its name");
        }
        let endpoint = records
            .iter()
            .find(|record| record.constant == "ENDPOINT_CHECK_TIMEOUT_ENV")
            .expect("endpoint documentation");
        assert_eq!(endpoint.default.as_deref(), Some("10.0"));
    }

    #[test]
    fn diagnosis_error_rate_accepts_valid_thresholds() {
        let defaults = OperatorConfig::from_map(&BTreeMap::new()).expect("defaults");
        assert_eq!(defaults.diagnosis.fail_above_error_rate, 1.0);
        for (value, expected) in [("0.2", 0.2), (" 0.2 ", 0.2), ("1e-3", 0.001), ("1", 1.0)] {
            let config = OperatorConfig::from_map(&env(&[(
                "AIPERF_K8S_DIAGNOSIS_FAIL_ABOVE_ERROR_RATE",
                value,
            )]))
            .expect("valid threshold");
            assert_eq!(config.diagnosis.fail_above_error_rate, expected);
        }
    }

    #[test]
    fn diagnosis_error_rate_rejects_out_of_range_values_at_startup() {
        for value in ["0", "-0.2", "2"] {
            assert!(
                matches!(
                    OperatorConfig::from_map(&env(&[(
                        "AIPERF_K8S_DIAGNOSIS_FAIL_ABOVE_ERROR_RATE",
                        value
                    )])),
                    Err(ConfigError::OutOfRange {
                        name: "AIPERF_K8S_DIAGNOSIS_FAIL_ABOVE_ERROR_RATE",
                        ..
                    })
                ),
                "out-of-range diagnosis threshold must fail startup: {value}"
            );
        }
    }

    #[test]
    fn diagnosis_error_rate_rejects_unparsable_values_at_startup() {
        // Grammar refusals (not a number at all) are InvalidType.
        for value in ["not-a-number", ""] {
            assert!(
                matches!(
                    OperatorConfig::from_map(&env(&[(
                        "AIPERF_K8S_DIAGNOSIS_FAIL_ABOVE_ERROR_RATE",
                        value
                    )])),
                    Err(ConfigError::InvalidType {
                        name: "AIPERF_K8S_DIAGNOSIS_FAIL_ABOVE_ERROR_RATE",
                        ..
                    })
                ),
                "malformed diagnosis threshold must fail startup: {value}"
            );
        }
        // Non-finite values parse under `allow_inf_nan=True` but fail the
        // field's bounds, exactly as the oracle's `gt=0, le=1` refuses them:
        // every NaN comparison is false, and `inf` exceeds the cap.
        for value in ["NaN", "inf", "-inf"] {
            assert!(
                matches!(
                    OperatorConfig::from_map(&env(&[(
                        "AIPERF_K8S_DIAGNOSIS_FAIL_ABOVE_ERROR_RATE",
                        value
                    )])),
                    Err(ConfigError::OutOfRange {
                        name: "AIPERF_K8S_DIAGNOSIS_FAIL_ABOVE_ERROR_RATE",
                        ..
                    })
                ),
                "non-finite diagnosis threshold must fail its bounds: {value}"
            );
        }
    }

    /// The oracle's `AIPERF_K8S_DIAGNOSIS_*` group has five controls. The
    /// four detector controls are validated at operator startup with the
    /// oracle bounds, exactly like the error-rate gate above, so a malformed
    /// override fails closed by name instead of being silently ignored.
    #[test]
    fn diagnosis_detector_controls_are_validated_at_startup() {
        for (name, rejected) in [
            (
                "AIPERF_K8S_DIAGNOSIS_STALLED_PENDING_THRESHOLD_SECONDS",
                "0.5",
            ),
            (
                "AIPERF_K8S_DIAGNOSIS_STALLED_RUNNING_THRESHOLD_SECONDS",
                "7200",
            ),
            ("AIPERF_K8S_DIAGNOSIS_HIGH_ERROR_RATE_THRESHOLD", "1.5"),
            ("AIPERF_K8S_DIAGNOSIS_HIGH_LATENCY_P99_MULTIPLIER", "0.5"),
        ] {
            let result = OperatorConfig::from_map(&env(&[(name, rejected)]));
            assert!(
                matches!(&result, Err(ConfigError::OutOfRange { name: reported, .. }) if *reported == name),
                "{name}={rejected} must fail startup by name: {result:?}"
            );
        }
    }

    #[test]
    fn unbounded_above_floats_accept_infinity_like_the_oracle() {
        // The oracle declares `ge=0` with no `le`, so `inf` is accepted
        // (probe-confirmed) and reads as "no timeout".
        for value in ["inf", "1e400"] {
            let config = OperatorConfig::from_map(&env(&[("AIPERF_JOB_TIMEOUT_SECONDS", value)]))
                .expect("the oracle accepts an infinite job timeout");
            assert!(config.job_timeout_seconds.is_infinite(), "{value}");
        }
        // NaN and `-inf` fail the `ge=0` bound; so does a finite negative.
        for value in ["nan", "-inf", "-1"] {
            assert!(
                matches!(
                    OperatorConfig::from_map(&env(&[("AIPERF_JOB_TIMEOUT_SECONDS", value)])),
                    Err(ConfigError::OutOfRange {
                        name: "AIPERF_JOB_TIMEOUT_SECONDS",
                        ..
                    })
                ),
                "{value} must fail the ge=0 bound"
            );
        }
        // `gt=0` with no `le` accepts `inf` the same way.
        let config = OperatorConfig::from_map(&env(&[(
            "AIPERF_COMPLETION_CLAIM_TRUST_WINDOW_SECONDS",
            "inf",
        )]))
        .expect("the oracle accepts an infinite trust window");
        assert!(config.completion_claim_trust_window_seconds.is_infinite());
        assert!(matches!(
            OperatorConfig::from_map(&env(&[(
                "AIPERF_COMPLETION_CLAIM_TRUST_WINDOW_SECONDS",
                "nan"
            )])),
            Err(ConfigError::OutOfRange { .. })
        ));
    }

    #[test]
    fn endpoint_bounds_refuse_non_finite_values() {
        // The oracle declares finite lower and upper bounds on both fields.
        for name in [
            "AIPERF_ENDPOINT_CHECK_TIMEOUT",
            "AIPERF_ENDPOINT_CHECK_DNS_RETRY_DELAY",
        ] {
            for value in ["inf", "-inf", "nan"] {
                assert!(
                    matches!(
                        OperatorConfig::from_map(&env(&[(name, value)])),
                        Err(ConfigError::OutOfRange { name: refused, .. }) if refused == name
                    ),
                    "{name}={value} must be refused as non-finite"
                );
            }
        }
    }

    #[test]
    fn empty_environment_yields_the_documented_defaults() {
        let config = OperatorConfig::from_map(&BTreeMap::new()).expect("defaults parse");

        assert_eq!(config.job_timeout_seconds, 0.0);
        assert_eq!(config.pod_restart_threshold, 3);
        assert_eq!(config.metrics_port, 9090);
        assert_eq!(config.endpoint_check_timeout, 10.0);
        assert_eq!(config.endpoint_check_dns_retries, 3);
        assert_eq!(config.endpoint_check_dns_retry_delay, 5.0);
        assert_eq!(config.preflight_timeout, 30.0);
        assert!(!config.preflight_strict_resources);
        assert_eq!(config.preflight_strict_confirm_seconds, 12.0);
        assert_eq!(config.client_cache_max_entries, 200);
        assert_eq!(config.completion_claim_trust_window_seconds, 900.0);
        assert_eq!(config.configmap_propagation_delay_seconds, 10.0);
        assert!(!config.mutating_routes_enabled);
        assert_eq!(config.mutating_routes_token, "");
        assert_eq!(config.cluster_name, "");
        assert_eq!(config.operator_id, "");
        assert_eq!(config.claim_lease_seconds, 300);

        assert_eq!(config.monitor.interval, 10.0);
        assert_eq!(config.monitor.initial_delay, 5.0);
        assert_eq!(config.monitor.missing_jobset_settle_delay_seconds, 2.0);

        assert_eq!(config.results.dir, PathBuf::from("/data"));
        assert_eq!(config.results.server_port, 8081);
        assert_eq!(config.results.k8s_init_timeout_sec, 10.0);
        assert_eq!(config.results.max_retries, 5);
        assert_eq!(config.results.retry_delay, 2.0);
        assert_eq!(config.results.download_timeout_seconds, 300.0);
        assert_eq!(config.results.download_max_concurrency, 5);
        assert_eq!(config.results.retry_max_delay_seconds, 30.0);
        assert_eq!(config.results.retry_backoff_multiplier, 2.0);
        assert_eq!(config.results.cleanup_interval_seconds, 86_400.0);
        assert_eq!(config.results.cleanup_initial_delay_seconds, 3600.0);
        assert_eq!(config.results.cleanup_idle_seconds, 3600.0);
        assert_eq!(config.results.gzip_minimum_size_bytes, 500);
        assert_eq!(config.results.ttl_days, 30);
        assert!(config.results.compress_on_disk);
        assert_eq!(config.results.retain_runs, 10);
        assert_eq!(config.results.retain_days, 0);
        assert_eq!(config.results.transient_fetch_retry_budget_sec, 60.0);
        assert_eq!(config.results.transient_fetch_retry_delay_sec, 5.0);
        assert_eq!(config.results.phase_settle_attempts, 3);
        assert_eq!(config.results.phase_settle_delay_sec, 2.0);

        assert_eq!(config.progress.max_retries, 3);
        assert_eq!(config.progress.request_timeout_seconds, 10.0);
        assert_eq!(config.progress.initial_backoff_sec, 0.5);
        assert_eq!(config.progress.backoff_multiplier, 2.0);

        assert_eq!(config.reconcile.conflict_retry_delay_seconds, 1.0);
        assert_eq!(config.reconcile.event_retry_delay_seconds, 5.0);
        assert_eq!(config.reconcile.persistence_retry_delay_seconds, 10.0);
        assert_eq!(config.reconcile.state_retry_delay_seconds, 15.0);
        assert_eq!(config.reconcile.create_harvest_retry_delay_seconds, 30.0);
        assert_eq!(config.reconcile.sweep_harvest_max_stagnant_attempts, 20);
        assert_eq!(config.reconcile.ttl_delete_retry_delay_seconds, 60.0);

        assert_eq!(
            config.service.base_url,
            "http://aiperf-operator.aiperf-system:8081"
        );

        assert_eq!(config.dashboard.port, 0);
        assert!(!config.dashboard.proxy_enabled);
        assert_eq!(config.dashboard.proxy_max_body_bytes, 33_554_432);

        assert!(!config.admission.enabled);
        assert_eq!(config.admission.port, 8443);
        assert_eq!(config.admission.cert_file, None);
        assert_eq!(config.admission.key_file, None);
        assert_eq!(config.admission.validate_timeout_seconds, 5.0);
        assert_eq!(config.admission.file_check_interval_seconds, 60.0);
        assert_eq!(
            config.admission.failure_policy,
            AdmissionFailurePolicy::Ignore
        );

        assert!(config.eval.slot_registry.is_empty());

        assert_eq!(config.watchdog.pending_threshold_seconds, 30.0);
        assert_eq!(config.watchdog.pending_critical_threshold_seconds, 90.0);
        assert_eq!(config.watchdog.crashloop_restart_threshold, 2);
        assert_eq!(config.controller_heartbeat.interval_seconds, 10.0);
        assert_eq!(config.controller_heartbeat.expiry_seconds, 30.0);
    }

    #[test]
    fn watchdog_and_heartbeat_groups_parse_and_validate() {
        let config = OperatorConfig::from_map(&env(&[
            ("AIPERF_K8S_WATCHDOG_PENDING_THRESHOLD_SECONDS", "45"),
            (
                "AIPERF_K8S_WATCHDOG_PENDING_CRITICAL_THRESHOLD_SECONDS",
                "120",
            ),
            ("AIPERF_K8S_WATCHDOG_CRASHLOOP_RESTART_THRESHOLD", "4"),
            ("AIPERF_K8S_CONTROLLER_HEARTBEAT_INTERVAL_SECONDS", "15"),
            ("AIPERF_K8S_CONTROLLER_HEARTBEAT_EXPIRY_SECONDS", "60"),
        ]))
        .expect("valid overrides parse");
        assert_eq!(config.watchdog.pending_threshold_seconds, 45.0);
        assert_eq!(config.watchdog.pending_critical_threshold_seconds, 120.0);
        assert_eq!(config.watchdog.crashloop_restart_threshold, 4);
        assert_eq!(config.controller_heartbeat.interval_seconds, 15.0);
        assert_eq!(config.controller_heartbeat.expiry_seconds, 60.0);

        // The Python model_validator refuses an expiry below twice the
        // interval: a single missed heartbeat would otherwise read as gone.
        let inconsistent = OperatorConfig::from_map(&env(&[
            ("AIPERF_K8S_CONTROLLER_HEARTBEAT_INTERVAL_SECONDS", "20"),
            ("AIPERF_K8S_CONTROLLER_HEARTBEAT_EXPIRY_SECONDS", "30"),
        ]));
        assert!(matches!(
            inconsistent,
            Err(ConfigError::Inconsistent { .. })
        ));

        for (name, value) in [
            ("AIPERF_K8S_WATCHDOG_PENDING_THRESHOLD_SECONDS", "0"),
            (
                "AIPERF_K8S_WATCHDOG_PENDING_CRITICAL_THRESHOLD_SECONDS",
                "3601",
            ),
            ("AIPERF_K8S_WATCHDOG_CRASHLOOP_RESTART_THRESHOLD", "0"),
            ("AIPERF_K8S_CONTROLLER_HEARTBEAT_INTERVAL_SECONDS", "0"),
        ] {
            assert!(
                matches!(
                    OperatorConfig::from_map(&env(&[(name, value)])),
                    Err(ConfigError::OutOfRange { .. })
                ),
                "{name}={value} must be refused"
            );
        }
    }

    #[test]
    fn admission_certificate_poll_interval_is_configurable_and_positive() {
        const NAME: &str = "AIPERF_ADMISSION_WEBHOOK_FILE_CHECK_INTERVAL_SECONDS";
        let config = OperatorConfig::from_map(&env(&[(NAME, "0.25")])).expect("valid interval");
        assert_eq!(config.admission.file_check_interval_seconds, 0.25);
        for value in ["0", "-1", "NaN", "inf"] {
            assert!(
                OperatorConfig::from_map(&env(&[(NAME, value)])).is_err(),
                "{NAME}={value} must be refused"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn parity_non_unicode_environment_is_controlled_and_redacted() {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;
        let invalid = OsString::from_vec(vec![0xff]);
        let entries = [
            (invalid.clone(), "ignored".into()),
            ("UNRELATED".into(), invalid.clone()),
            ("AIPERF_METRICS_PORT".into(), "8080".into()),
        ];
        let map = collect_process_environment(entries).unwrap();
        assert_eq!(OperatorConfig::from_map(&map).unwrap().metrics_port, 8080);
        for key in [
            "AIPERF_METRICS_PORT",
            "AIPERF_OPERATOR_MUTATING_ROUTES_TOKEN",
        ] {
            let error = collect_process_environment([(key.into(), invalid.clone())]).unwrap_err();
            assert!(matches!(error, ConfigError::NonUnicodeEnvironment));
            assert!(!error.to_string().contains("ff"));
        }
    }

    #[test]
    fn parity_sweep_child_poll_defaults_bounds_and_cross_constraints() {
        const POLL: &str = "AIPERF_SWEEP_CONTROLLER_CHILD_POLL_INTERVAL_SECONDS";
        const CANCEL: &str = "AIPERF_SWEEP_CONTROLLER_CANCEL_GRACE_SECONDS";
        const MISSING: &str = "AIPERF_SWEEP_CONTROLLER_CHILD_MISSING_TIMEOUT_SECONDS";
        assert_eq!(
            SweepControllerSettings::from_map(&env(&[]))
                .unwrap()
                .child_poll_interval_seconds,
            5.0
        );
        for value in ["0.25", " 1.5 ", "1_0", "120"] {
            assert!(
                SweepControllerSettings::from_map(&env(&[(POLL, value)])).is_ok(),
                "{value}"
            );
        }
        for value in ["0", "-1", "nan", "inf", "300.01", "invalid"] {
            assert!(
                SweepControllerSettings::from_map(&env(&[(POLL, value)])).is_err(),
                "{value}"
            );
        }
        assert!(SweepControllerSettings::from_map(&env(&[(POLL, "120.01")])).is_err());
        assert!(SweepControllerSettings::from_map(&env(&[(POLL, "300"), (CANCEL, "300")])).is_ok());
        assert!(
            SweepControllerSettings::from_map(&env(&[
                (POLL, "300"),
                (CANCEL, "300"),
                (MISSING, "299")
            ]))
            .is_err()
        );
        for key in [CANCEL, MISSING] {
            assert!(
                SweepControllerSettings::from_map(&env(&[(POLL, "0.5"), (key, "0.5")])).is_ok()
            );
            for value in ["0", "-1", "3600.01", "nan", "inf"] {
                assert!(
                    SweepControllerSettings::from_map(&env(&[(key, value)])).is_err(),
                    "{key}={value}"
                );
            }
        }
    }

    #[test]
    fn unknown_variables_are_ignored() {
        let config = OperatorConfig::from_map(&env(&[
            ("AIPERF_SOMETHING_NEW", "1"),
            ("UNRELATED", "x"),
            ("AIPERF_RESULTS_DIR", "/mnt/results"),
        ]))
        .expect("unknown keys do not fail");
        assert_eq!(config.results.dir, PathBuf::from("/mnt/results"));
    }

    #[test]
    fn out_of_range_values_are_refused() {
        let cases: &[(&str, &str, &str)] = &[
            ("AIPERF_POD_RESTART_THRESHOLD", "101", "0..=100"),
            ("AIPERF_METRICS_PORT", "70000", "0..=65535"),
            ("AIPERF_ENDPOINT_CHECK_DNS_RETRIES", "0", "1..=10"),
            ("AIPERF_ENDPOINT_CHECK_DNS_RETRY_DELAY", "0.1", "0.5..=60"),
            ("AIPERF_RESULTS_RETAIN_RUNS", "0", "1..=10000"),
            (
                "AIPERF_RESULTS_PHASE_SETTLE_DELAY_SEC",
                "0.05",
                "0.1..=30.0",
            ),
            ("AIPERF_OPERATOR_MONITOR_INTERVAL", "0", "> 0 and <= 3600"),
            ("AIPERF_ENDPOINT_CHECK_TIMEOUT", "0", "> 0 and <= 300"),
            ("AIPERF_PREFLIGHT_TIMEOUT", "0", "> 0 and <= 120"),
            ("AIPERF_PREFLIGHT_STRICT_CONFIRM_SECONDS", "-1", "0..=120"),
            ("AIPERF_PREFLIGHT_STRICT_CONFIRM_SECONDS", "121", "0..=120"),
            ("AIPERF_COMPLETION_CLAIM_TRUST_WINDOW_SECONDS", "0", "> 0"),
            ("AIPERF_RESULTS_K8S_INIT_TIMEOUT_SEC", "0", "> 0 and <= 120"),
            (
                "AIPERF_RESULTS_DOWNLOAD_TIMEOUT_SECONDS",
                "0",
                "> 0 and <= 3600",
            ),
            (
                "AIPERF_RESULTS_CLEANUP_INTERVAL_SECONDS",
                "0",
                "> 0 and <= 604800",
            ),
            (
                "AIPERF_OPERATOR_PROGRESS_REQUEST_TIMEOUT_SECONDS",
                "0",
                "> 0 and <= 300",
            ),
            (
                "AIPERF_OPERATOR_PROGRESS_INITIAL_BACKOFF_SEC",
                "0",
                "> 0 and <= 60",
            ),
            (
                "AIPERF_ADMISSION_WEBHOOK_VALIDATE_TIMEOUT_SECONDS",
                "0",
                "> 0 and <= 25.0",
            ),
            (
                "AIPERF_DASHBOARD_PROXY_MAX_BODY_BYTES",
                "10",
                "1024..=4294967296",
            ),
            ("AIPERF_OPERATOR_CLAIM_LEASE_SECONDS", "9", "10..=86400"),
            ("AIPERF_OPERATOR_CLAIM_LEASE_SECONDS", "86401", "10..=86400"),
        ];
        for (name, value, constraint) in cases {
            let error = OperatorConfig::from_map(&env(&[(name, value)]))
                .expect_err("out-of-range value must be refused");
            match error {
                ConfigError::OutOfRange {
                    name: reported,
                    constraint: reported_constraint,
                } => {
                    assert_eq!(reported, *name);
                    assert_eq!(reported_constraint, *constraint);
                }
                other => panic!("expected OutOfRange for {name}, got {other:?}"),
            }
        }
    }

    #[test]
    fn non_numeric_values_are_refused_without_reflecting_them() {
        let error = OperatorConfig::from_map(&env(&[("AIPERF_METRICS_PORT", "not-a-port")]))
            .expect_err("non-numeric value must be refused");
        let rendered = error.to_string();
        assert!(rendered.contains("AIPERF_METRICS_PORT"));
        assert!(!rendered.contains("not-a-port"));
    }

    #[test]
    fn backoff_cap_below_initial_delay_is_inconsistent() {
        let error = OperatorConfig::from_map(&env(&[
            ("AIPERF_RESULTS_RETRY_DELAY", "30"),
            ("AIPERF_RESULTS_RETRY_MAX_DELAY_SECONDS", "5"),
        ]))
        .expect_err("cap below initial delay must be refused");
        assert!(matches!(error, ConfigError::Inconsistent { .. }));
    }

    #[test]
    fn equal_backoff_cap_and_initial_delay_are_accepted() {
        let config = OperatorConfig::from_map(&env(&[
            ("AIPERF_RESULTS_RETRY_DELAY", "5"),
            ("AIPERF_RESULTS_RETRY_MAX_DELAY_SECONDS", "5"),
        ]))
        .expect("equal values satisfy the >= rule");
        assert_eq!(config.results.retry_delay, 5.0);
        assert_eq!(config.results.retry_max_delay_seconds, 5.0);
    }

    #[test]
    fn operator_prefixed_alias_wins_over_the_bare_spelling() {
        let config = OperatorConfig::from_map(&env(&[
            ("AIPERF_MUTATING_ROUTES_ENABLED", "true"),
            ("AIPERF_OPERATOR_MUTATING_ROUTES_ENABLED", "false"),
            ("AIPERF_MUTATING_ROUTES_TOKEN", "bare"),
            ("AIPERF_OPERATOR_MUTATING_ROUTES_TOKEN", "prefixed"),
        ]))
        .expect("aliases parse");
        assert!(!config.mutating_routes_enabled);
        assert_eq!(config.mutating_routes_token, "prefixed");
    }

    #[test]
    fn bare_alias_is_used_when_the_prefixed_one_is_absent() {
        let config = OperatorConfig::from_map(&env(&[
            ("AIPERF_MUTATING_ROUTES_ENABLED", "true"),
            ("AIPERF_MUTATING_ROUTES_TOKEN", "bare"),
        ]))
        .expect("aliases parse");
        assert!(config.mutating_routes_enabled);
        assert_eq!(config.mutating_routes_token, "bare");
    }

    #[test]
    fn eval_slot_registry_parses_and_requires_unique_control_namespaces() {
        let slots = r#"[
            {"name":"slot-a","controlNamespace":"aiperf-control","submissionNamespaces":["bench-a"]},
            {"name":"slot-b","controlNamespace":"aiperf-control-2","submissionNamespaces":["bench-b"]}
        ]"#;
        let config =
            OperatorConfig::from_map(&env(&[("AIPERF_OPERATOR_EVAL_SLOT_REGISTRY", slots)]))
                .expect("valid registry parses");
        assert_eq!(config.eval.slot_registry.len(), 2);
        assert_eq!(config.eval.slot_registry[0].name, "slot-a");
        assert_eq!(
            config.eval.slot_registry[0].control_namespace,
            "aiperf-control"
        );
        assert_eq!(
            config.eval.slot_registry[0].submission_namespaces,
            ["bench-a"]
        );

        let duplicate = r#"[
            {"name":"slot-a","controlNamespace":"aiperf-control","submissionNamespaces":["bench-a"]},
            {"name":"slot-b","controlNamespace":"aiperf-control","submissionNamespaces":["bench-b"]}
        ]"#;
        let error =
            OperatorConfig::from_map(&env(&[("AIPERF_OPERATOR_EVAL_SLOT_REGISTRY", duplicate)]))
                .expect_err("duplicate control namespace must be refused");
        assert!(matches!(error, ConfigError::Inconsistent { .. }));
    }

    #[test]
    fn eval_slot_registry_refuses_empty_and_accepts_null() {
        // pydantic-settings JSON-decodes the variable: an empty or
        // whitespace-only string is a decode failure (the oracle raises
        // `SettingsError` at startup), while a JSON `null` reads as the
        // field's default — an empty registry.
        for value in ["", "  "] {
            assert!(
                matches!(
                    OperatorConfig::from_map(&env(&[(
                        "AIPERF_OPERATOR_EVAL_SLOT_REGISTRY",
                        value
                    )])),
                    Err(ConfigError::InvalidType {
                        name: "AIPERF_OPERATOR_EVAL_SLOT_REGISTRY",
                        ..
                    })
                ),
                "empty registry spelling must fail startup: {value:?}"
            );
        }
        for value in ["null", " null ", "[]"] {
            let config =
                OperatorConfig::from_map(&env(&[("AIPERF_OPERATOR_EVAL_SLOT_REGISTRY", value)]))
                    .expect("null/empty-list registry parses");
            assert!(config.eval.slot_registry.is_empty(), "{value:?}");
        }
    }

    #[test]
    fn admission_tls_files_are_optional_but_recorded() {
        let config = OperatorConfig::from_map(&env(&[
            ("AIPERF_ADMISSION_WEBHOOK_ENABLED", "true"),
            ("AIPERF_ADMISSION_WEBHOOK_CERT_FILE", "/tls/tls.crt"),
            ("AIPERF_ADMISSION_WEBHOOK_KEY_FILE", "/tls/tls.key"),
        ]))
        .expect("admission settings parse");
        assert!(config.admission.enabled);
        assert_eq!(
            config.admission.cert_file,
            Some(PathBuf::from("/tls/tls.crt"))
        );
        assert_eq!(
            config.admission.key_file,
            Some(PathBuf::from("/tls/tls.key"))
        );
    }

    #[test]
    fn admission_failure_policy_defaults_to_ignore_and_parses_the_chart_spellings() {
        const NAME: &str = "AIPERF_ADMISSION_WEBHOOK_FAILURE_POLICY";
        // Unset defaults to Ignore, matching the chart's default.
        assert_eq!(
            OperatorConfig::from_map(&BTreeMap::new())
                .expect("defaults")
                .admission
                .failure_policy,
            AdmissionFailurePolicy::Ignore
        );
        // The chart renders the case-sensitive `Ignore`/`Fail` spellings
        // verbatim; both must parse.
        for (value, expected) in [
            ("Ignore", AdmissionFailurePolicy::Ignore),
            ("Fail", AdmissionFailurePolicy::Fail),
        ] {
            let config =
                OperatorConfig::from_map(&env(&[(NAME, value)])).expect("valid failure policy");
            assert_eq!(config.admission.failure_policy, expected, "{value}");
        }
        // An unknown spelling fails startup rather than silently defaulting
        // to one policy or the other.
        for value in ["ignore", "fail", "FAIL", "FailOpen", "", "Ignore,Fail"] {
            assert!(
                matches!(
                    OperatorConfig::from_map(&env(&[(NAME, value)])),
                    Err(ConfigError::InvalidType { name, .. }) if name == NAME
                ),
                "{NAME}={value:?} must be refused"
            );
        }
    }

    #[test]
    fn boolean_spellings_match_the_accepted_set() {
        for truthy in ["1", "true", "TRUE", "yes", "on"] {
            let config =
                OperatorConfig::from_map(&env(&[("AIPERF_RESULTS_COMPRESS_ON_DISK", truthy)]))
                    .expect("boolean parses");
            assert!(config.results.compress_on_disk, "{truthy} should be true");
        }
        for falsy in ["0", "false", "FALSE", "no", "off"] {
            let config =
                OperatorConfig::from_map(&env(&[("AIPERF_RESULTS_COMPRESS_ON_DISK", falsy)]))
                    .expect("boolean parses");
            assert!(!config.results.compress_on_disk, "{falsy} should be false");
        }
        assert!(
            OperatorConfig::from_map(&env(&[("AIPERF_RESULTS_COMPRESS_ON_DISK", "maybe")]))
                .is_err()
        );
    }

    #[test]
    fn boolean_spellings_include_pydantic_single_letters() {
        for truthy in ["t", "T", "y", "Y"] {
            let config =
                OperatorConfig::from_map(&env(&[("AIPERF_RESULTS_COMPRESS_ON_DISK", truthy)]))
                    .expect("boolean parses");
            assert!(config.results.compress_on_disk, "{truthy} should be true");
        }
        for falsy in ["f", "F", "n", "N"] {
            let config =
                OperatorConfig::from_map(&env(&[("AIPERF_RESULTS_COMPRESS_ON_DISK", falsy)]))
                    .expect("boolean parses");
            assert!(!config.results.compress_on_disk, "{falsy} should be false");
        }
        // pydantic does not trim booleans, so a padded spelling stays refused.
        for padded in [" true", "false ", "\t1\n"] {
            assert!(
                OperatorConfig::from_map(&env(&[("AIPERF_RESULTS_COMPRESS_ON_DISK", padded)]))
                    .is_err(),
                "{padded:?} must stay refused"
            );
        }
    }

    #[test]
    fn int_spellings_match_pydantic_coercion() {
        for (raw, expected) in [
            ("9090", 9090),
            (" 9090 ", 9090),
            ("9090.0", 9090),
            ("9090.00", 9090),
            ("1_000", 1000),
            ("1_0.0", 10),
            ("+9090", 9090),
            ("-9090", -9090),
            ("09090", 9090),
        ] {
            assert_eq!(
                aiperf_core::env::parse_python_int(raw),
                Some(expected),
                "{raw:?}"
            );
        }
        for raw in [
            "9090.5", "1e3", "9.0e2", ".0", "0.", "1_000_", "_1000", "1__000", "+_1", "0x10", "",
        ] {
            assert_eq!(aiperf_core::env::parse_python_int(raw), None, "{raw:?}");
        }
        // The same coercion reaches a setting, bounded by its own range.
        let config = OperatorConfig::from_map(&env(&[("AIPERF_RESULTS_MAX_RETRIES", " 1_0 ")]))
            .expect("underscore and whitespace spellings parse");
        assert_eq!(config.results.max_retries, 10);
        assert!(
            OperatorConfig::from_map(&env(&[("AIPERF_RESULTS_MAX_RETRIES", "9090.5")])).is_err()
        );
    }

    #[test]
    fn float_spellings_match_pydantic_coercion() {
        for (raw, expected) in [(" 1.5 ", 1.5), ("1_0.5", 10.5), ("+1", 1.0), (".01", 0.01)] {
            let config = OperatorConfig::from_map(&env(&[("AIPERF_RESULTS_RETRY_DELAY", raw)]))
                .unwrap_or_else(|error| panic!("{raw:?} must parse: {error}"));
            assert_eq!(config.results.retry_delay, expected, "{raw:?}");
        }
        // `AIPERF_RESULTS_RETRY_DELAY` is `0..=60`, so non-finite values fail
        // the bounds (pydantic comparison semantics) rather than a blanket
        // finiteness gate, as do the bounded endpoint-check fields.
        for raw in [
            "inf", "-inf", "nan", "Infinity", " 1_0", "1_0 ", "1__0", "_1", "1_",
        ] {
            assert!(
                OperatorConfig::from_map(&env(&[("AIPERF_RESULTS_RETRY_DELAY", raw)])).is_err(),
                "{raw:?} must stay refused"
            );
        }
    }

    /// Build a registry JSON list from one slot's camelCase fields.
    fn slot_registry(name: &str, control: &str, submissions: &[&str]) -> String {
        let submissions: Vec<String> = submissions.iter().map(|s| format!("{s:?}")).collect();
        format!(
            r#"[{{"name":{name:?},"controlNamespace":{control:?},"submissionNamespaces":[{}]}}]"#,
            submissions.join(",")
        )
    }

    fn registry_error(name: &str, control: &str, submissions: &[&str]) -> ConfigError {
        OperatorConfig::from_map(&env(&[(
            "AIPERF_OPERATOR_EVAL_SLOT_REGISTRY",
            &slot_registry(name, control, submissions),
        )]))
        .expect_err("registry entry must be refused")
    }

    #[test]
    fn eval_slot_registry_requires_dns_labels() {
        // 63 characters is the RFC 1123 ceiling; 64 is over it.
        let max = "a".repeat(63);
        let over = "a".repeat(64);
        assert!(
            OperatorConfig::from_map(&env(&[(
                "AIPERF_OPERATOR_EVAL_SLOT_REGISTRY",
                &slot_registry(&max, "aiperf-control", &["bench-a"]),
            )]))
            .is_ok()
        );

        for (name, control, submissions) in [
            (&over[..], "aiperf-control", vec!["bench-a"]),
            ("slot-a", &over[..], vec!["bench-a"]),
            ("slot-a", "aiperf-control", vec![&over[..]]),
            ("Slot-A", "aiperf-control", vec!["bench-a"]),
            ("-slot", "aiperf-control", vec!["bench-a"]),
            ("slot-", "aiperf-control", vec!["bench-a"]),
            ("", "aiperf-control", vec!["bench-a"]),
            ("slot_a", "aiperf-control", vec!["bench-a"]),
        ] {
            let error = registry_error(name, control, &submissions);
            assert!(
                matches!(error, ConfigError::NotAdmissible { .. }),
                "{name:?}/{control:?}/{submissions:?} must be refused, got {error}"
            );
        }
    }

    #[test]
    fn eval_slot_registry_requires_a_submission_namespace() {
        let error = registry_error("slot-a", "aiperf-control", &[]);
        assert!(matches!(error, ConfigError::NotAdmissible { .. }));
    }

    #[test]
    fn eval_slot_registry_refuses_protected_namespaces() {
        for protected in ["default", "dynamo-system", "kube-system", "kube-public"] {
            let error = registry_error("slot-a", protected, &["bench-a"]);
            assert!(
                matches!(error, ConfigError::NotAdmissible { .. }),
                "control namespace {protected:?} must be refused"
            );
            let error = registry_error("slot-a", "aiperf-control", &[protected]);
            assert!(
                matches!(error, ConfigError::NotAdmissible { .. }),
                "submission namespace {protected:?} must be refused"
            );
        }
        // A near-miss is not protected: only the exact names and `kube-` are.
        assert!(
            OperatorConfig::from_map(&env(&[(
                "AIPERF_OPERATOR_EVAL_SLOT_REGISTRY",
                &slot_registry("slot-a", "aiperf-control", &["kubelet-bench", "defaults"]),
            )]))
            .is_ok()
        );
    }

    /// Every documented default must be the default the parser actually applies.
    /// Setting only the documented variable must reproduce the unset
    /// configuration exactly, which also catches a default the grammar rejects.
    #[test]
    fn documented_defaults_match_the_parsed_defaults() {
        let defaults = OperatorConfig::from_map(&BTreeMap::new()).expect("defaults");
        let sweep_defaults = SweepControllerSettings::from_map(&BTreeMap::new()).expect("defaults");
        for doc in documented_reads() {
            let Some(default) = doc.default else {
                continue;
            };
            let env = BTreeMap::from([(doc.name.clone(), default.clone())]);
            if doc.name.starts_with("AIPERF_SWEEP_CONTROLLER_") {
                let parsed = SweepControllerSettings::from_map(&env).unwrap_or_else(|error| {
                    panic!(
                        "{} documents the default {default:?}, which the parser rejects: {error}",
                        doc.name
                    )
                });
                assert_eq!(
                    parsed, sweep_defaults,
                    "{} documents a default that differs from the unset sweep configuration",
                    doc.name
                );
                continue;
            }
            let parsed = OperatorConfig::from_map(&env).unwrap_or_else(|error| {
                panic!(
                    "{} documents the default {default:?}, which the parser rejects: {error}",
                    doc.name
                )
            });
            assert_eq!(
                parsed, defaults,
                "{} documents the default {default:?}, which does not reproduce the \
                 unset configuration",
                doc.name
            );
        }
    }

    /// The `AIPERF_*` names a parser source mentions outside its comments.
    ///
    /// Comments are stripped first: a doc comment that quotes a variable name
    /// is documentation, not a read, and counting it would let the check pass
    /// on a setting the parser never consults.
    fn read_env_names(
        source: &str,
        documented: &[DocumentedRead],
    ) -> std::collections::BTreeSet<String> {
        let mut names = std::collections::BTreeSet::new();
        let mut in_name_declaration = false;
        for line in source.lines() {
            if in_name_declaration {
                if line.contains(';') {
                    in_name_declaration = false;
                }
                continue;
            }
            let code = line.split("//").next().unwrap_or(line);
            if documented.iter().any(|doc| {
                let marker = format!("const {}:", doc.constant);
                code.contains(&marker)
            }) {
                in_name_declaration = !code.contains(';');
                continue;
            }
            for doc in documented {
                let reference = format!("::{}", doc.constant);
                if code.contains(&reference) {
                    names.insert(doc.name.clone());
                }
            }
            let mut rest = code;
            while let Some(start) = rest.find("\"AIPERF_") {
                let tail = &rest[start + 1..];
                let Some(end) = tail.find('"') else {
                    break;
                };
                let name = &tail[..end];
                // The scan sees everything up to the next quote, which includes
                // diagnostic sentences such as
                // `"AIPERF_X entry is not admissible: …"`. A setting name is
                // upper-case ASCII with underscores and nothing else.
                let is_setting_name = !name.is_empty()
                    && name
                        .chars()
                        .all(|ch| ch.is_ascii_uppercase() || ch.is_ascii_digit() || ch == '_');
                // The bare prefix appears in `starts_with("AIPERF_")`; it names
                // no setting.
                if is_setting_name && name.len() > "AIPERF_".len() {
                    names.insert(name.to_owned());
                }
                rest = &tail[end..];
            }
        }
        names
    }

    /// An explicitly empty path variable is the current directory, as pydantic
    /// coerces `Path("")` to `Path(".")`.
    #[test]
    fn empty_path_settings_coerce_to_the_current_directory() {
        let config = OperatorConfig::from_map(&env(&[
            ("AIPERF_RESULTS_DIR", ""),
            ("AIPERF_ADMISSION_WEBHOOK_CERT_FILE", ""),
            ("AIPERF_ADMISSION_WEBHOOK_KEY_FILE", ""),
        ]))
        .expect("empty path settings parse");
        assert_eq!(config.results.dir, PathBuf::from("."));
        assert_eq!(config.admission.cert_file, Some(PathBuf::from(".")));
        assert_eq!(config.admission.key_file, Some(PathBuf::from(".")));
    }

    /// `from_map` reads the map it is given on every call and holds no process
    /// cache; a resolved configuration never mutates.
    ///
    /// The three settings the pinned Python reads per call site
    /// (`CLIENT_CACHE_MAX_ENTRIES`, `DASHBOARD.PORT`, `RESULTS.COMPRESS_ON_DISK`)
    /// are latched in both implementations: Python's `OperatorEnvironment` is a
    /// module-level singleton created at import, and the native operator
    /// resolves this struct once at startup. Nothing re-reads the process
    /// environment after that.
    #[test]
    fn from_map_reads_the_current_map_on_every_call() {
        let first = OperatorConfig::from_map(&env(&[
            ("AIPERF_CLIENT_CACHE_MAX_ENTRIES", "7"),
            ("AIPERF_DASHBOARD_PORT", "7100"),
            ("AIPERF_RESULTS_COMPRESS_ON_DISK", "false"),
        ]))
        .expect("first");
        assert_eq!(first.client_cache_max_entries, 7);
        assert_eq!(first.dashboard.port, 7100);
        assert!(!first.results.compress_on_disk);

        let second = OperatorConfig::from_map(&env(&[
            ("AIPERF_CLIENT_CACHE_MAX_ENTRIES", "9"),
            ("AIPERF_DASHBOARD_PORT", "7200"),
            ("AIPERF_RESULTS_COMPRESS_ON_DISK", "true"),
        ]))
        .expect("second");
        assert_eq!(second.client_cache_max_entries, 9);
        assert_eq!(second.dashboard.port, 7200);
        assert!(second.results.compress_on_disk);

        // Each config is a snapshot: resolving a second one never mutates the
        // first, and no consumer re-reads the process environment behind it.
        assert_eq!(
            first.client_cache_max_entries, 7,
            "a resolved configuration never mutates"
        );
        assert_eq!(
            first.dashboard.port, 7100,
            "a resolved configuration never mutates"
        );
        assert!(
            !first.results.compress_on_disk,
            "a resolved configuration never mutates"
        );
    }

    /// Pins the accepted narrow divergence for a bare group-name variable.
    ///
    /// The Python settings model decodes `AIPERF_RESULTS=<json>` into the whole
    /// `RESULTS` group. The whole-group JSON name is unsupported here, to avoid
    /// a second configuration grammar. Native reads each setting's own
    /// variable and treats the bare group name as an unknown `AIPERF_*` key,
    /// which the root `extra="allow"` contract ignores. This is not a parity
    /// claim.
    #[test]
    fn whole_group_json_override_is_ignored_per_accepted_decision() {
        let group_json = r#"{"DIR":"/from-group-json","SERVER_PORT":9999}"#;
        let config = OperatorConfig::from_map(&env(&[("AIPERF_RESULTS", group_json)]))
            .expect("a group name is an ignored unknown key");
        assert_eq!(config.results.dir, PathBuf::from("/data"));
        assert_eq!(config.results.server_port, 8081);

        let config = OperatorConfig::from_map(&env(&[
            ("AIPERF_RESULTS", group_json),
            ("AIPERF_RESULTS_DIR", "/from-own-variable"),
        ]))
        .expect("config");
        assert_eq!(
            config.results.dir,
            PathBuf::from("/from-own-variable"),
            "the setting's own variable is the only accepted surface"
        );
    }

    /// The machine check must see a new read and must not see a comment.
    #[test]
    fn read_env_name_extraction_ignores_comments_and_catches_new_reads() {
        let source = "\
// AIPERF_COMMENTED_ONLY is documentation, not a read.
let value = parse_f64(env, \"AIPERF_NEWLY_ADDED_SETTING\", 1.0)?;
let prefixed = value.starts_with(\"AIPERF_\");";
        let names = read_env_names(source, &[]);
        assert!(
            names.contains("AIPERF_NEWLY_ADDED_SETTING"),
            "a new read must be detected: {names:?}"
        );
        assert!(
            !names.contains("AIPERF_COMMENTED_ONLY"),
            "a comment must not count as a read: {names:?}"
        );
        assert!(
            !names.iter().any(|name| name == "AIPERF_"),
            "the bare prefix is not a setting"
        );
        let documented = [DocumentedRead {
            constant: "SETTING_ENV".to_owned(),
            name: "AIPERF_SETTING".to_owned(),
            default: None,
        }];
        let declaration = "const SETTING_ENV: &str = \"AIPERF_SETTING\";";
        assert!(
            read_env_names(declaration, &documented).is_empty(),
            "a documentation declaration is not its own read"
        );
        let read = "let value = parse_f64(env, Self::SETTING_ENV, 1.0)?;";
        assert!(
            read_env_names(read, &documented).contains("AIPERF_SETTING"),
            "an associated constant read is detected"
        );
        // A diagnostic sentence that starts with a setting name is not a read:
        // only an exact identifier literal names a setting.
        let diagnostic = "\
return Err(ConfigError::Inadmissible {
    reason: \"AIPERF_OPERATOR_EVAL_SLOT_REGISTRY entry is not admissible: control\",
});";
        let names = read_env_names(diagnostic, &[]);
        assert!(
            names.is_empty(),
            "a diagnostic sentence must yield no setting names: {names:?}"
        );
    }

    /// Every `AIPERF_*` name the parser mentions must be documented, and every
    /// documented name must be one the parser mentions.
    ///
    /// The annotated name constants beside the parser own this documentation.
    /// A setting the parser reads without an annotation is invisible to operators;
    /// a documented setting the parser never reads is a lie. The check derives
    /// both sets instead of repeating either list.
    #[test]
    fn documented_and_read_environment_sets_agree() {
        let source = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/operator/config.rs"
        ));
        let parser = source
            .split("#[cfg(test)]")
            .next()
            .expect("the parser section precedes the test module");
        let documented = documented_reads();
        let read = read_env_names(parser, &documented);
        let documented: std::collections::BTreeSet<String> =
            documented.into_iter().map(|doc| doc.name).collect();

        let read_only: Vec<_> = read.difference(&documented).cloned().collect();
        let documented_only: Vec<_> = documented.difference(&read).cloned().collect();
        assert!(
            read_only.is_empty() && documented_only.is_empty(),
            "read-but-undocumented={read_only:?} documented-but-unread={documented_only:?}"
        );
    }

    #[test]
    fn eval_slot_registry_refuses_duplicate_submission_namespaces() {
        let error = registry_error("slot-a", "aiperf-control", &["bench-a", "bench-a"]);
        assert!(matches!(error, ConfigError::NotAdmissible { .. }));
    }

    /// The Helm chart is the deployment contract for these settings, so the
    /// chart's values and this crate's defaults must agree: a port the chart
    /// binds but the operator does not expect (or the reverse) is invisible
    /// until a live cluster fails.
    ///
    /// Replaces the Python AIPerf operator's chart-consistency check, which
    /// read its Pydantic defaults.
    #[test]
    fn helm_chart_values_match_the_operator_defaults() {
        let chart = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../deploy/helm/aiperf-operator");
        let values: serde_yaml::Value = serde_yaml::from_str(
            &std::fs::read_to_string(chart.join("values.yaml")).expect("chart values.yaml"),
        )
        .expect("values.yaml parses");
        let defaults = OperatorConfig::from_map(&BTreeMap::new()).expect("defaults");

        let chart_results_port = values["resultsServer"]["port"]
            .as_u64()
            .expect("resultsServer.port is an integer");
        assert_eq!(
            u64::from(defaults.results.server_port),
            chart_results_port,
            "AIPERF_RESULTS_SERVER_PORT default must match Values.resultsServer.port"
        );
        assert_eq!(
            u64::from(defaults.metrics_port),
            values["operator"]["metrics"]["port"]
                .as_u64()
                .expect("operator.metrics.port is an integer"),
            "AIPERF_METRICS_PORT default must match Values.operator.metrics.port"
        );
        // The controller API port is rendered as the controller Pod's
        // prometheus.io/port annotation, bound by the controller role, and
        // dialed by the operator and the results-server bridge. The chart's
        // default must be the port the role's own default binds.
        assert_eq!(
            values["operator"]["env"]["apiServicePort"]
                .as_str()
                .expect("operator.env.apiServicePort is a string"),
            "9090",
            "Values.operator.env.apiServicePort must match the controller API default"
        );
        // The base URL carries both the service name and the results port the
        // chart binds, so a renamed service or a moved port cannot drift.
        assert_eq!(
            defaults.service.base_url,
            format!("http://aiperf-operator.{DEFAULT_OPERATOR_NAMESPACE}:{chart_results_port}"),
            "AIPERF_OPERATOR_BASE_URL default must target the chart's results service"
        );
        assert_eq!(
            defaults.eval.slot_registry.len(),
            values["eval"]["slots"]
                .as_sequence()
                .expect("eval.slots is a sequence")
                .len(),
            "the default eval slot registry must match Values.eval.slots"
        );

        // Every documented install command must target the namespace the
        // operator's own default assumes, so the README cannot quietly
        // document a different deployment.
        let readme = std::fs::read_to_string(chart.join("README.md")).expect("chart README.md");
        let namespaces = readme_install_namespaces(&readme);
        assert!(
            !namespaces.is_empty(),
            "the chart README documents no helm install/upgrade command"
        );
        for namespace in namespaces {
            assert_eq!(
                namespace, DEFAULT_OPERATOR_NAMESPACE,
                "chart README install command must target {DEFAULT_OPERATOR_NAMESPACE}"
            );
        }
    }

    /// The namespaces named by the README's `helm install`/`helm upgrade`
    /// commands, scoped to fenced code blocks and to those two subcommands.
    ///
    /// Scoping is the point: prose or a values table that merely mentions the
    /// namespace must not satisfy a gate that claims to validate the install
    /// *command*.
    fn readme_install_namespaces(markdown: &str) -> Vec<String> {
        let mut namespaces = Vec::new();
        let mut in_fence = false;
        let mut block = String::new();
        // The trailing fence closes a block the document left open.
        for line in markdown.lines().chain(std::iter::once("```")) {
            if line.trim_start().starts_with("```") {
                if in_fence {
                    collect_install_namespaces(&block, &mut namespaces);
                    block.clear();
                }
                in_fence = !in_fence;
            } else if in_fence {
                block.push_str(line);
                block.push(' ');
            }
        }
        namespaces
    }

    fn collect_install_namespaces(block: &str, namespaces: &mut Vec<String>) {
        for command in block.split("helm ").skip(1) {
            let Some(rest) = command
                .strip_prefix("install ")
                .or_else(|| command.strip_prefix("upgrade "))
            else {
                continue;
            };
            let tokens: Vec<&str> = rest.split_whitespace().collect();
            let namespace = tokens
                .iter()
                .enumerate()
                .find_map(|(index, token)| {
                    if let Some(value) = token.strip_prefix("--namespace=") {
                        Some(value)
                    } else if *token == "--namespace" || *token == "-n" {
                        tokens.get(index + 1).copied()
                    } else {
                        None
                    }
                })
                .unwrap_or("");
            namespaces.push(namespace.to_owned());
        }
    }

    #[test]
    fn readme_install_namespaces_reads_commands_not_prose() {
        let cases = [
            (
                "```bash\nhelm install aiperf-operator deploy/helm/aiperf-operator \\\n  --namespace aiperf-system --create-namespace\n```\n",
                vec!["aiperf-system"],
            ),
            (
                "```bash\nhelm install aiperf-operator ./deploy/helm/aiperf-operator -n aiperf-system\n```\n",
                vec!["aiperf-system"],
            ),
            (
                "```bash\nhelm upgrade --install aiperf-operator ./deploy/helm/aiperf-operator --namespace=aiperf-system\n```\n",
                vec!["aiperf-system"],
            ),
            (
                "```bash\nhelm install aiperf-operator ./deploy/helm/aiperf-operator\n```\n",
                vec![""],
            ),
            // Prose, a values table, and an unrelated fenced command are not
            // install commands and must not satisfy the namespace gate.
            (
                "Install into `--namespace aiperf-system` as usual.\n",
                vec![],
            ),
            ("| `x` | see `--namespace aiperf-system` |\n", vec![]),
            (
                "```bash\nkubectl get pods --namespace aiperf-system\n```\n",
                vec![],
            ),
        ];
        for (markdown, expected) in cases {
            assert_eq!(
                readme_install_namespaces(markdown),
                expected,
                "unexpected namespace scan for {markdown:?}"
            );
        }
    }
}
