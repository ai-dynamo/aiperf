// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Scenario-lock runtime helpers and context-overflow classification.

use crate::graph::recorded_agent::CanonicalReplayFixture;
use aiperf_core::config::model::config::AGENTPERF_V2_SCENARIO;
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::graph::driver::ReplayTaskIdentity;
use aiperf_core::model::report::agentx_provenance::{
    AGENTX_PRESET_SCENARIO, AGENTX_SCENARIO, AGENTX_WEKA_HF_REPO,
};

/// Local unpinned Weka trace loader identifier.
pub const WEKA_TRACE_LOADER: &str = "weka_trace";
/// HF-hosted Weka loader identifier (Python `_WEKA_HF_LOADER`).
pub const WEKA_HF_LOADER: &str = "weka_hf";
/// Local unpinned Mooncake trace loader identifier.
pub const MOONCAKE_TRACE_LOADER: &str = "mooncake_trace";
/// InferenceX's diagnostic AgentX profile duration.
pub const AGENTX_FAST_PROFILE_DURATION_SECONDS: f64 = 1_200.0;
/// InferenceX's diagnostic AgentX cache-pressure warmup budget per lane.
pub const AGENTX_FAST_WARMUP_REQUESTS_PER_LANE: u32 = 1;

/// Process environment name consumed by the HTTP socket owner. This is not a
/// second environment registration; `SocketConfig` owns parsing and documentation.
const HTTP_TCP_USER_TIMEOUT_ENV: &str = "AIPERF_HTTP_TCP_USER_TIMEOUT";

/// Scenario-supplied CLI defaults (Python `ScenarioSpec.cli_defaults`, merged
/// by `_apply_scenario_defaults`). `None` means the
/// scenario declares no default for that flag.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ScenarioCliDefaults {
    pub endpoint_type: Option<&'static str>,
    pub streaming: Option<bool>,
    /// Seconds.
    pub stats_interval: Option<f64>,
    pub random_seed: Option<u64>,
    pub failed_request_threshold: Option<f64>,
    pub warmup_requests_per_lane: Option<u32>,
    /// Seconds.
    pub warmup_grace_period: Option<f64>,
    /// Seconds.
    pub trace_idle_gap_cap_seconds: Option<f64>,
    pub use_server_token_count: Option<bool>,
    pub no_gpu_telemetry: Option<bool>,
    /// Oracle `conversation_num_dataset_entries`.
    pub num_dataset_entries: Option<u32>,
    /// Seconds (oracle `slice_duration`).
    pub slice_duration_seconds: Option<f64>,
}

/// One runtime environment default supplied by a scenario.
///
/// `group` and `key` use the oracle's `Environment` spelling; the native
/// process variable is `AIPERF_{group}_{key}`. Values are stored in their
/// normalized child-process spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScenarioEnvironmentDefault {
    pub group: &'static str,
    pub key: &'static str,
    pub value: &'static str,
}

/// Dataset configuration timeout, seconds. The AgentX preset supplies a
/// run-scoped default of 1800 when this is unset; explicit values win.
///
/// @env type: f64 (finite, 1..=100000 seconds)
/// @env default: 300 validation base; 1800 for the agentx preset
/// @env description: Dataset configuration timeout in seconds. The `agentx` preset supplies its run-scoped default when unset; native validates and propagates the effective value for child-owner compatibility but has no consumer that enforces it.
pub const DATASET_CONFIGURATION_TIMEOUT_ENV: &str = "AIPERF_DATASET_CONFIGURATION_TIMEOUT";

/// Profile configure timeout, seconds. Must be at least the dataset
/// configuration timeout after scenario defaults and explicit values merge.
///
/// @env type: f64 (finite, 1..=100000 seconds)
/// @env default: 600 validation base; 1800 for the agentx preset
/// @env description: Profile configure timeout in seconds. The `agentx` preset supplies its run-scoped default when unset; native validates the effective value against the dataset configuration timeout and propagates it for child-owner compatibility, but no native consumer enforces it.
pub const SERVICE_PROFILE_CONFIGURE_TIMEOUT_ENV: &str = "AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT";

/// A scenario environment setting was not in the native registry or an
/// effective explicit/default value failed oracle-compatible validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScenarioEnvironmentError {
    message: String,
}

impl ScenarioEnvironmentError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl std::fmt::Display for ScenarioEnvironmentError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for ScenarioEnvironmentError {}

/// Validated, run-scoped scenario environment defaults.
///
/// The parent process environment is never mutated. Missing defaults are
/// applied explicitly to child commands; explicit inherited values win by
/// omission from that overlay. Parent-side consumers read the same resolved
/// value through an explicit accessor. Dropping this value cannot leak
/// settings into another run, so success and error cleanup are structural.
#[derive(Debug, Clone, Default)]
pub struct ScenarioEnvironment {
    /// Missing defaults with their child-process variable names.
    child_defaults: Vec<(&'static str, ScenarioEnvironmentDefault)>,
}

/// The closed set of scenario settings that have a native owner.
#[derive(Debug, Clone, Copy)]
enum ScenarioSetting {
    DatasetConfigurationTimeout,
    ServiceProfileConfigureTimeout,
    UiRealtimeMetricsEnabled,
    HttpTcpUserTimeout,
}

impl ScenarioSetting {
    fn of(default: &ScenarioEnvironmentDefault) -> Option<Self> {
        match (default.group, default.key) {
            ("DATASET", "CONFIGURATION_TIMEOUT") => Some(Self::DatasetConfigurationTimeout),
            ("SERVICE", "PROFILE_CONFIGURE_TIMEOUT") => Some(Self::ServiceProfileConfigureTimeout),
            ("UI", "REALTIME_METRICS_ENABLED") => Some(Self::UiRealtimeMetricsEnabled),
            ("HTTP", "TCP_USER_TIMEOUT") => Some(Self::HttpTcpUserTimeout),
            _ => None,
        }
    }

    fn env_name(self) -> &'static str {
        match self {
            Self::DatasetConfigurationTimeout => DATASET_CONFIGURATION_TIMEOUT_ENV,
            Self::ServiceProfileConfigureTimeout => SERVICE_PROFILE_CONFIGURE_TIMEOUT_ENV,
            Self::UiRealtimeMetricsEnabled => "AIPERF_UI_REALTIME_METRICS_ENABLED",
            Self::HttpTcpUserTimeout => HTTP_TCP_USER_TIMEOUT_ENV,
        }
    }
}

impl ScenarioEnvironment {
    /// Resolve a registered scenario against explicit process settings.
    pub fn for_scenario(name: Option<&str>) -> Result<Self, ScenarioEnvironmentError> {
        let defaults = name
            .and_then(get_scenario)
            .map_or(&[][..], |spec| spec.environment_defaults);
        Self::with_defaults(defaults)
    }

    /// Resolve an explicit default set. The closed native registry currently
    /// contains exactly AgentX's four settings; adding another scenario key
    /// requires registering its native owner and validation here.
    pub fn with_defaults(
        defaults: &[ScenarioEnvironmentDefault],
    ) -> Result<Self, ScenarioEnvironmentError> {
        let mut resolved = Self::default();
        let mut dataset_timeout = 300.0;
        let mut service_timeout = 600.0;
        for default in defaults {
            let Some(setting) = ScenarioSetting::of(default) else {
                return Err(ScenarioEnvironmentError::new(format!(
                    "Unknown environment setting: {}.{}",
                    default.group, default.key
                )));
            };
            let name = setting.env_name();
            let explicit = aiperf_core::env::read_raw(name)
                .map_err(|error| ScenarioEnvironmentError::new(error.to_string()))?;
            let effective = explicit.as_deref().unwrap_or(default.value);
            match setting {
                ScenarioSetting::DatasetConfigurationTimeout => {
                    dataset_timeout = parse_timeout_seconds(name, effective)?;
                }
                ScenarioSetting::ServiceProfileConfigureTimeout => {
                    service_timeout = parse_timeout_seconds(name, effective)?;
                }
                ScenarioSetting::UiRealtimeMetricsEnabled => {
                    aiperf_core::env::parse_python_bool(
                        name,
                        effective,
                        aiperf_core::env::BoolValueRedaction::Expose,
                    )
                    .map_err(|error| ScenarioEnvironmentError::new(error.to_string()))?;
                }
                ScenarioSetting::HttpTcpUserTimeout => {
                    aiperf_core::transport_sdk::socket::SocketConfig::from_read(|setting| {
                        Ok((setting == HTTP_TCP_USER_TIMEOUT_ENV).then(|| effective.to_owned()))
                    })
                    .map_err(|error| ScenarioEnvironmentError::new(error.to_string()))?;
                }
            }
            if explicit.is_none() {
                resolved.child_defaults.push((name, *default));
            }
        }
        if service_timeout < dataset_timeout {
            return Err(ScenarioEnvironmentError::new(format!(
                "AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT: {service_timeout} must be greater than or equal to AIPERF_DATASET_CONFIGURATION_TIMEOUT: {dataset_timeout}"
            )));
        }
        Ok(resolved)
    }

    /// Apply only missing defaults to one child command. The command inherits
    /// explicit parent settings normally, so they take precedence by design.
    pub fn apply_to(&self, command: &mut std::process::Command) {
        for (name, default) in &self.child_defaults {
            command.env(name, default.value);
        }
    }

    /// The scenario's realtime-metrics default when the process left it unset.
    /// `profile_progress` applies the same boolean parser to this value and an
    /// explicit environment value, with the latter taking precedence.
    pub fn realtime_metrics_default(&self) -> Option<&'static str> {
        self.child_defaults
            .iter()
            .find(|(_, default)| (default.group, default.key) == ("UI", "REALTIME_METRICS_ENABLED"))
            .map(|(_, default)| default.value)
    }
}

fn parse_timeout_seconds(name: &'static str, raw: &str) -> Result<f64, ScenarioEnvironmentError> {
    aiperf_core::env::parse_oracle_float(raw)
        .filter(|value| value.is_finite() && (1.0..=100_000.0).contains(value))
        .ok_or_else(|| {
            ScenarioEnvironmentError::new(format!(
                "{name} rejected: expected a finite number in 1..=100000 seconds"
            ))
        })
}

/// A named benchmark-scenario invariant lock (Python `ScenarioSpec`). Frozen
/// truth; the resolver auto-fills defaults and validates user conflicts.
#[derive(Debug, Clone, PartialEq)]
pub struct ScenarioSpec {
    /// Scenario identifier, e.g. `"inferencex-agentx-mvp"`.
    pub name: String,
    /// Required timing mode (e.g. `"agentic_replay"`).
    pub timing_mode: String,
    /// Require `ignore_eos`.
    pub require_ignore_eos: bool,
    /// Require `use_think_time_only`.
    pub require_use_think_time_only: bool,
    /// Require streaming.
    pub require_streaming: bool,
    /// Forbid `ignore_trace_delays`.
    pub forbid_ignore_trace_delays: bool,
    /// Forbid input truncation.
    pub forbid_input_truncation: bool,
    /// Allowed loader identifiers.
    pub require_loader: Vec<String>,
    /// Minimum benchmark duration (seconds).
    pub min_benchmark_duration_seconds: i64,
    /// Default benchmark duration (seconds).
    pub default_benchmark_duration_seconds: Option<i64>,
    /// Default trajectory-start min ratio.
    pub default_trajectory_start_min_ratio: Option<f64>,
    /// Default trajectory-start max ratio.
    pub default_trajectory_start_max_ratio: Option<f64>,
    /// Inter-turn delay cap (seconds).
    pub inter_turn_delay_cap_seconds: Option<f64>,
    /// Trace idle-gap cap (seconds).
    pub trace_idle_gap_cap_seconds: Option<f64>,
    /// Default global system-idle cap (seconds); applied only when unset.
    pub system_idle_gap_cap_seconds: Option<f64>,
    /// Reject an authored per-turn delay cap.
    pub forbid_inter_turn_delay_cap: bool,
    /// Required cache-bust target.
    pub require_cache_bust: Option<CacheBustTarget>,
    /// Minimum fraction of each duration-based profiling phase that must
    /// contain TTFT or inter-token-latency observations. `None` disables the
    /// post-run check. Runtime validates eligible duration-bounded phases from
    /// actual phase lifecycle starts while the accumulator is live. Cancelled
    /// runs are exempt; missing starts and inadequate coverage fail the run
    /// after its reports and exports have been persisted.
    pub minimum_profile_metric_coverage_ratio: Option<f64>,
    /// Generic canonical recorded-agent replay policy when this scenario has one.
    pub recorded_agent: Option<RecordedAgentScenarioLock>,
    /// Evenly spaced lanes on one loop of the dataset's sessions, each measuring
    /// one slice, instead of a random start per lane (Python `ScenarioSpec.loop`).
    pub loop_rules: Option<LoopRules>,
    /// CLI defaults this scenario supplies for flags the caller left unset
    /// (Python `ScenarioSpec.cli_defaults`). Empty for a lock-only scenario.
    pub cli_defaults: ScenarioCliDefaults,
    /// Runtime process defaults grouped by oracle `Environment` subsystem
    /// (Python `ScenarioSpec.environment_defaults`). Explicit environment
    /// settings win; the native profile scopes these to the run and children.
    pub environment_defaults: &'static [ScenarioEnvironmentDefault],
    /// HTTP `X-Session-Affinity` derivation default for this scenario's
    /// executed `agentic_replay` phases. AgentX scenarios omit the header;
    /// AgentPerf v2 derives it. See [`http_session_affinity_default`].
    pub agentic_replay_session_affinity: bool,
}

/// The `inferencex-agentx-mvp` scenario (Python `INFERENCEX_AGENTX_MVP`).
pub fn inferencex_agentx_mvp() -> ScenarioSpec {
    let loaders = [
        "semianalysis_cc_traces_weka_with_subagents",
        "semianalysis_cc_traces_weka_with_subagents_256k",
        "semianalysis_cc_traces_weka_with_subagents_060226",
        "semianalysis_cc_traces_weka_with_subagents_060226_256k",
        "semianalysis_cc_traces_weka_with_subagents_060526",
        "semianalysis_cc_traces_weka_with_subagents_060526_256k",
        "semianalysis_cc_traces_weka_with_subagents_060826",
        "semianalysis_cc_traces_weka_with_subagents_060826_256k",
        "semianalysis_cc_traces_weka_061326",
        "semianalysis_cc_traces_weka_061326_256k",
        "semianalysis_cc_traces_weka_061526",
        "semianalysis_cc_traces_weka_061526_256k",
        "semianalysis_cc_traces_weka_062126",
        "semianalysis_cc_traces_weka_062126_256k",
        "weka_trace",
        "weka_hf",
        "mooncake_trace",
    ];
    ScenarioSpec {
        name: "inferencex-agentx-mvp".to_string(),
        timing_mode: "agentic_replay".to_string(),
        require_ignore_eos: true,
        require_use_think_time_only: false,
        require_streaming: true,
        forbid_ignore_trace_delays: true,
        forbid_input_truncation: true,
        require_loader: loaders.iter().map(|s| s.to_string()).collect(),
        min_benchmark_duration_seconds: 900,
        default_benchmark_duration_seconds: Some(1800),
        default_trajectory_start_min_ratio: Some(0.0),
        default_trajectory_start_max_ratio: Some(1.0),
        inter_turn_delay_cap_seconds: None,
        trace_idle_gap_cap_seconds: None,
        system_idle_gap_cap_seconds: Some(10.0),
        forbid_inter_turn_delay_cap: true,
        require_cache_bust: Some(CacheBustTarget::FirstTurnPrefix),
        minimum_profile_metric_coverage_ratio: Some(0.95),
        recorded_agent: None,
        loop_rules: None,
        cli_defaults: ScenarioCliDefaults::default(),
        environment_defaults: &[],
        agentic_replay_session_affinity: false,
    }
}

/// The distinct named AgentX preset scenario (Python `AGENTX`).
///
/// The oracle declares it as `INFERENCEX_AGENTX_MVP.model_copy(update=...)`,
/// so every invariant lock, the loader allowlist, the 900-second minimum, the
/// ten-second system-idle cap, the first-turn-prefix cache bust and the 0.95
/// metric-coverage ratio are inherited unchanged. Only the name, the default
/// duration, the trajectory-start window, the CLI default bundle and the
/// runtime environment-default bundle differ.
#[must_use]
pub fn agentx() -> ScenarioSpec {
    ScenarioSpec {
        name: AGENTX_PRESET_SCENARIO.to_string(),
        default_benchmark_duration_seconds: Some(3600),
        default_trajectory_start_min_ratio: Some(0.25),
        default_trajectory_start_max_ratio: Some(0.75),
        cli_defaults: ScenarioCliDefaults {
            endpoint_type: Some("chat"),
            streaming: Some(true),
            stats_interval: Some(30.0),
            random_seed: Some(42),
            failed_request_threshold: Some(0.10),
            warmup_requests_per_lane: Some(10),
            warmup_grace_period: Some(1800.0),
            trace_idle_gap_cap_seconds: Some(300.0),
            use_server_token_count: Some(true),
            no_gpu_telemetry: Some(true),
            num_dataset_entries: Some(393),
            slice_duration_seconds: Some(1.0),
        },
        environment_defaults: &[
            ScenarioEnvironmentDefault {
                group: "DATASET",
                key: "CONFIGURATION_TIMEOUT",
                value: "1800.0",
            },
            ScenarioEnvironmentDefault {
                group: "SERVICE",
                key: "PROFILE_CONFIGURE_TIMEOUT",
                value: "1800.0",
            },
            ScenarioEnvironmentDefault {
                group: "UI",
                key: "REALTIME_METRICS_ENABLED",
                value: "True",
            },
            ScenarioEnvironmentDefault {
                group: "HTTP",
                key: "TCP_USER_TIMEOUT",
                value: "900000",
            },
        ],
        ..inferencex_agentx_mvp()
    }
}

/// Generic lock data for the registry-owned recorded-agent workload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedAgentScenarioLock {
    /// Required fixture workload name.
    pub workload_name: String,
    /// Required PinchBench image reference.
    pub pinch_image: String,
    /// Exact worker cardinality.
    pub workers: u32,
    /// Exact worker group cardinality.
    pub worker_groups: u32,
}

/// The comparable canonical recorded-agent replay scenario.
#[must_use]
pub fn recorded_agent_default() -> ScenarioSpec {
    ScenarioSpec {
        name: "recorded-agent-default".to_string(),
        timing_mode: "agentic_replay".to_string(),
        require_ignore_eos: false,
        require_use_think_time_only: false,
        require_streaming: true,
        forbid_ignore_trace_delays: true,
        forbid_input_truncation: true,
        require_loader: vec!["agent_recording".to_string()],
        min_benchmark_duration_seconds: 0,
        default_benchmark_duration_seconds: None,
        default_trajectory_start_min_ratio: None,
        default_trajectory_start_max_ratio: None,
        inter_turn_delay_cap_seconds: None,
        trace_idle_gap_cap_seconds: None,
        system_idle_gap_cap_seconds: None,
        forbid_inter_turn_delay_cap: false,
        require_cache_bust: None,
        minimum_profile_metric_coverage_ratio: None,
        recorded_agent: Some(RecordedAgentScenarioLock {
            workload_name: "recorded-agent-five-v1".to_string(),
            pinch_image: "aiperf-recorded-agent-pinchbench:v1".to_string(),
            workers: 1,
            worker_groups: 1,
        }),
        loop_rules: None,
        cli_defaults: ScenarioCliDefaults::default(),
        environment_defaults: &[],
        agentic_replay_session_affinity: false,
    }
}

/// The AgentPerf v2 loop scenario (Python `AGENTPERF_V2`).
///
/// Fields the oracle declaration leaves out keep the oracle `ScenarioSpec`
/// defaults: no think-time, inter-turn, trace-idle or system-idle cap, no
/// per-turn delay-cap prohibition and no metric-coverage floor.
#[must_use]
pub fn agentperf_v2() -> ScenarioSpec {
    ScenarioSpec {
        name: AGENTPERF_V2_SCENARIO.to_string(),
        timing_mode: "agentic_replay".to_string(),
        require_ignore_eos: false,
        require_use_think_time_only: false,
        require_streaming: true,
        forbid_ignore_trace_delays: true,
        forbid_input_truncation: true,
        require_loader: vec!["agentperf_v2".to_string(), "dag_jsonl".to_string()],
        min_benchmark_duration_seconds: 1,
        default_benchmark_duration_seconds: Some(43_200),
        default_trajectory_start_min_ratio: Some(0.0),
        default_trajectory_start_max_ratio: Some(1.0),
        inter_turn_delay_cap_seconds: None,
        trace_idle_gap_cap_seconds: None,
        system_idle_gap_cap_seconds: None,
        forbid_inter_turn_delay_cap: false,
        require_cache_bust: Some(CacheBustTarget::FirstTurnPrefix),
        minimum_profile_metric_coverage_ratio: None,
        recorded_agent: None,
        loop_rules: Some(LoopRules::agentperf_v2()),
        cli_defaults: ScenarioCliDefaults::default(),
        environment_defaults: &[],
        // The AgentPerf v2 oracle fork's transport derives `X-Session-Affinity`
        // from the correlation id by default, including under agentic replay.
        agentic_replay_session_affinity: true,
    }
}

/// Whether the named scenario lays lanes out on a loop (has [`LoopRules`]).
/// Unknown names are not loop scenarios; scenario resolution rejects them.
#[must_use]
pub fn is_loop_scenario(name: Option<&str>) -> bool {
    name.and_then(get_scenario)
        .is_some_and(|scenario| scenario.loop_rules.is_some())
}

/// How a scenario lays lanes out on the loop of sessions in its dataset
/// (Python `LoopRules`). Construction validates every field, so a held value
/// is always usable by [`crate::agentx::loop_layout::LoopLayout::build`].
#[derive(Debug, Clone, PartialEq)]
pub struct LoopRules {
    burn_in_seconds: f64,
    ramp_seconds: f64,
    set_hours: Vec<f64>,
    longest_pass_seconds: f64,
}

/// A [`LoopRules`] field is non-finite or out of range.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopRulesError {
    field: &'static str,
    requirement: &'static str,
}

impl std::fmt::Display for LoopRulesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "loop rule {} must be {}", self.field, self.requirement)
    }
}

impl std::error::Error for LoopRulesError {}

impl LoopRules {
    /// Validate loop rules: every value finite, burn-in and ramp `>= 0`, the
    /// longest pass `> 0`, and at least one set length, each `> 0` hours.
    pub fn new(
        burn_in_seconds: f64,
        ramp_seconds: f64,
        set_hours: Vec<f64>,
        longest_pass_seconds: f64,
    ) -> Result<Self, LoopRulesError> {
        let check = |ok: bool, field, requirement| {
            if ok {
                Ok(())
            } else {
                Err(LoopRulesError { field, requirement })
            }
        };
        check(
            burn_in_seconds.is_finite() && burn_in_seconds >= 0.0,
            "burn_in_seconds",
            "finite and >= 0",
        )?;
        check(
            ramp_seconds.is_finite() && ramp_seconds >= 0.0,
            "ramp_seconds",
            "finite and >= 0",
        )?;
        check(
            !set_hours.is_empty()
                && set_hours
                    .iter()
                    .all(|hours| hours.is_finite() && *hours > 0.0),
            "set_hours",
            "non-empty, finite and > 0",
        )?;
        check(
            longest_pass_seconds.is_finite() && longest_pass_seconds > 0.0,
            "longest_pass_seconds",
            "finite and > 0",
        )?;
        Ok(Self {
            burn_in_seconds,
            ramp_seconds,
            set_hours,
            longest_pass_seconds,
        })
    }

    /// The AgentPerf v2 rules: 15 minutes of burn-in, a 5-minute priming ramp,
    /// 16/32/64-hour nested sets and at most 75 minutes of loop per lane.
    fn agentperf_v2() -> Self {
        // Literal values satisfy every `new` check; a unit test pins that.
        Self {
            burn_in_seconds: 900.0,
            ramp_seconds: 300.0,
            set_hours: vec![16.0, 32.0, 64.0],
            longest_pass_seconds: 4_500.0,
        }
    }

    /// Loop time each lane replays, unmeasured, before its slice.
    #[must_use]
    pub fn burn_in_seconds(&self) -> f64 {
        self.burn_in_seconds
    }

    /// Time over which the priming requests are sent.
    #[must_use]
    pub fn ramp_seconds(&self) -> f64 {
        self.ramp_seconds
    }

    /// Loop lengths, in hours, of the nested sets low concurrencies use.
    #[must_use]
    pub fn set_hours(&self) -> &[f64] {
        &self.set_hours
    }

    /// Longest loop time one lane may have to replay.
    #[must_use]
    pub fn longest_pass_seconds(&self) -> f64 {
        self.longest_pass_seconds
    }
}

/// A specific scenario-lock conflict (Python `ScenarioViolation`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ScenarioViolation {
    /// The flag/field in conflict (e.g. `--streaming`).
    pub flag: String,
    /// The value the user provided.
    pub current_value: String,
    /// The value the scenario requires.
    pub required_value: String,
    /// Human-readable explanation.
    pub message: String,
}

impl std::fmt::Display for ScenarioViolation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}: got {:?}, required {:?} ({})",
            self.flag, self.current_value, self.required_value, self.message
        )
    }
}

/// Outcome of applying one boolean invariant lock (Python `_apply_*` shape).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LockResult {
    /// Already satisfied by the user's config.
    Satisfied,
    /// The scenario default was applied (the field was unset).
    Applied,
    /// The user explicitly set a conflicting value.
    Violated(ScenarioViolation),
}

/// Apply a `require_<x> == true` lock (streaming / ignore-eos pattern): already
/// true → satisfied; explicitly false → violation; unset false → apply default.
#[cfg(any(test, feature = "test-util"))]
pub fn apply_require_true(
    current: bool,
    explicitly_set: bool,
    flag: &str,
    message: &str,
) -> LockResult {
    if current {
        LockResult::Satisfied
    } else if explicitly_set {
        LockResult::Violated(ScenarioViolation {
            flag: flag.to_string(),
            current_value: "false".to_string(),
            required_value: "true".to_string(),
            message: message.to_string(),
        })
    } else {
        LockResult::Applied
    }
}

/// Apply a `forbid_<x>` lock (`x` must be false): already false → satisfied;
/// explicitly true → violation; unset true → apply default (force false).
#[cfg(any(test, feature = "test-util"))]
pub fn apply_forbid_true(
    current: bool,
    explicitly_set: bool,
    flag: &str,
    message: &str,
) -> LockResult {
    if !current {
        LockResult::Satisfied
    } else if explicitly_set {
        LockResult::Violated(ScenarioViolation {
            flag: flag.to_string(),
            current_value: "true".to_string(),
            required_value: "false".to_string(),
            message: message.to_string(),
        })
    } else {
        LockResult::Applied
    }
}

/// True when `loader` is in the scenario's allowed set (Python
/// `_apply_require_loader` membership). `None` loader is not allowed.
pub fn loader_allowed(loader: Option<&str>, allowed: &[String]) -> bool {
    match loader {
        Some(l) => allowed.iter().any(|a| a == l),
        None => false,
    }
}

/// Look up a registered scenario by name (Python `get_scenario`). `None` when
/// unknown.
pub fn get_scenario(name: &str) -> Option<ScenarioSpec> {
    match name {
        AGENTX_SCENARIO => Some(inferencex_agentx_mvp()),
        AGENTX_PRESET_SCENARIO => Some(agentx()),
        "recorded-agent-default" => Some(recorded_agent_default()),
        AGENTPERF_V2_SCENARIO => Some(agentperf_v2()),
        _ => None,
    }
}

/// Run-scoped HTTP `X-Session-Affinity` derivation default.
///
/// Generic and graph execution derive the header by default. A run that
/// executes `agentic_replay` phases instead takes its scenario's
/// [`ScenarioSpec::agentic_replay_session_affinity`]: off for AgentX scenarios
/// and for scenario-less or unknown-scenario replay, on for AgentPerf v2. An explicit
/// `AIPERF_HTTP_X_SESSION_AFFINITY_FROM_CORRELATION_ID` overrides either
/// default at transport construction.
#[must_use]
pub fn http_session_affinity_default(
    scenario: Option<&str>,
    executes_agentic_replay: bool,
) -> bool {
    !executes_agentic_replay
        || scenario
            .and_then(get_scenario)
            .is_some_and(|spec| spec.agentic_replay_session_affinity)
}

/// The loop rules of the run's scenario, when it replays a loop
/// (AgentPerf v2).
pub fn loop_rules_for(scenario: Option<&str>) -> Option<LoopRules> {
    scenario
        .and_then(get_scenario)
        .and_then(|spec| spec.loop_rules)
}

/// Whether a run's context-overflow records take the AGENTIC_REPLAY skip path
/// (Python `RecordProcessor._drop_agentic_overflow_records`): true exactly when
/// the named scenario is registered and locks `timing_mode = agentic_replay`.
/// No scenario, or an unknown one, keeps default error-emission behavior.
pub fn scenario_drops_agentic_overflow_records(scenario: Option<&str>) -> bool {
    scenario
        .and_then(get_scenario)
        .is_some_and(|spec| spec.timing_mode == "agentic_replay")
}

/// The dedicated violation for an unpinned local Mooncake corpus.
#[must_use]
pub fn local_mooncake_trace_violation(spec: &ScenarioSpec) -> ScenarioViolation {
    ScenarioViolation {
        flag: "--custom-dataset-type / --input-file".into(),
        current_value: "mooncake_trace (local, unpinned)".into(),
        required_value: format!(
            "pinned --public-dataset alias or --hf-weka-dataset {AGENTX_WEKA_HF_REPO}"
        ),
        message: format!(
            "scenario {:?} cannot verify corpus identity for a local mooncake_trace \
             file; use a with-subagents --public-dataset alias or \
             --hf-weka-dataset {AGENTX_WEKA_HF_REPO} for submission_valid=true, or \
             pass --unsafe-override for offline smoke tests (submission_valid=false)",
            spec.name
        ),
    }
}

/// Result of applying a scenario's invariant locks (Python `ScenarioOutcome`).
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize)]
pub struct ScenarioOutcome {
    /// The applied scenario name (`None` for a no-op / no scenario).
    pub scenario_name: Option<String>,
    /// Locks auto-filled or already satisfied.
    pub applied_locks: Vec<String>,
    /// Conflicts (empty on success; populated only under `unsafe_override`).
    pub violations: Vec<ScenarioViolation>,
    /// Submission validity (`Some(false)` under override, `Some(true)` on clean
    /// apply, `None` for the no-op outcome).
    pub submission_valid: Option<bool>,
    /// Reasons submission is invalid.
    pub submission_invalid_reasons: Vec<String>,
    /// Whether every manifest task completed successfully when completeness is required.
    pub complete: Option<bool>,
    /// Stable reasons a result is incomplete.
    pub incomplete_reasons: Vec<String>,
}

/// A hard scenario-lock failure (Python `ScenarioLockError`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScenarioLockError {
    /// The conflicting violations.
    pub violations: Vec<ScenarioViolation>,
    /// Whether `--unsafe-override` could bypass it.
    pub bypassable: bool,
}

impl std::fmt::Display for ScenarioLockError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "scenario lock failure ({} violation(s){}): {}",
            self.violations.len(),
            if self.bypassable {
                ", bypassable with --unsafe-override"
            } else {
                ""
            },
            self.violations
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; ")
        )
    }
}

impl std::error::Error for ScenarioLockError {}

/// The resolved fields that the canonical replay lock checks.
#[derive(Debug, Clone)]
pub struct RecordedAgentScenarioInputs {
    /// Ordered source task identity vector.
    pub task_order: Vec<ReplayTaskIdentity>,
    /// Canonical fixture manifest digest.
    pub manifest_digest: String,
    /// Canonical fixture recording digests.
    pub recording_digests: std::collections::BTreeMap<String, String>,
    /// Dataset format identity.
    pub dataset_format: String,
    /// Whether task tools execute on the real host.
    pub execute_tools: bool,
    /// Whether the active transport uses virtual time.
    pub virtual_clock: bool,
    /// Runtime worker count.
    pub workers: u32,
    /// Runtime worker group count.
    pub worker_groups: u32,
    /// Whether a trace can wrap/recycle.
    pub allow_wrap: bool,
    /// Whether sampling shuffles task order.
    pub shuffle: bool,
    /// Maximum configured concurrently active traces across executed phases.
    /// `None` means session admission is uncapped in at least one phase.
    pub active_traces: Option<usize>,
    /// Whether endpoint streaming is enabled.
    pub streaming: bool,
    /// Whether endpoint usage is authoritative for token counts.
    pub use_server_token_count: bool,
    /// Whether client input truncation is enabled.
    pub input_truncation: bool,
    /// Whether the metrics path is sketch-only.
    pub sketch_metrics: bool,
    /// Selected cache isolation mode.
    pub cache_isolation_mode: String,
    /// PinchBench environment image.
    pub pinch_image: String,
    /// Whether per-task warmup is enabled.
    pub warmup: bool,
    /// Free-form hardware description, with `unknown` allowed.
    pub hardware_description: Option<String>,
    /// Whether a prior run requested persistent resume.
    pub resume: bool,
    /// Whether the complete manifest reached successful terminal cleanup.
    pub complete: bool,
    /// User-authorized bypass for non-hard scenario conflicts.
    pub unsafe_override: bool,
}

impl RecordedAgentScenarioInputs {
    /// Construct the exact canonical lock projection for a fixture.
    #[must_use]
    pub fn canonical(fixture: &CanonicalReplayFixture) -> Self {
        Self {
            task_order: fixture
                .manifest
                .tasks
                .iter()
                .map(|task| task.identity.clone())
                .collect(),
            manifest_digest: fixture.manifest_digest.clone(),
            recording_digests: fixture.digest_index.recordings.clone(),
            dataset_format: "agent_recording".to_string(),
            execute_tools: true,
            virtual_clock: false,
            workers: 1,
            worker_groups: 1,
            allow_wrap: false,
            shuffle: false,
            active_traces: Some(1),
            streaming: true,
            use_server_token_count: true,
            input_truncation: false,
            sketch_metrics: false,
            cache_isolation_mode: "first_message_prefix".to_string(),
            pinch_image: "aiperf-recorded-agent-pinchbench:v1".to_string(),
            warmup: true,
            hardware_description: Some("unknown".to_string()),
            resume: false,
            complete: true,
            unsafe_override: false,
        }
    }
}

/// Apply the registry-owned canonical replay policy without widening AgentX semantics.
pub fn apply_recorded_agent_scenario_locks(
    inputs: &RecordedAgentScenarioInputs,
    fixture: &CanonicalReplayFixture,
) -> Result<ScenarioOutcome, ScenarioLockError> {
    let lock = match recorded_agent_default().recorded_agent {
        Some(lock) => lock,
        None => {
            return Err(ScenarioLockError {
                violations: vec![ScenarioViolation {
                    flag: "scenario.registry".to_string(),
                    current_value: "missing recorded-agent lock".to_string(),
                    required_value: "recorded-agent lock".to_string(),
                    message: "recorded-agent-default registry entry is incomplete".to_string(),
                }],
                bypassable: false,
            });
        }
    };
    let mut violations = Vec::new();
    let mut applied = Vec::new();
    let mut record = |is_valid: bool, flag: &str, current: String, required: String| {
        if is_valid {
            applied.push(flag.to_string());
        } else {
            violations.push(ScenarioViolation {
                flag: flag.to_string(),
                current_value: current,
                required_value: required,
                message: format!("scenario \"recorded-agent-default\" requires {flag}"),
            });
        }
    };
    record(
        inputs.dataset_format == "agent_recording",
        "dataset.format",
        inputs.dataset_format.clone(),
        "agent_recording".to_string(),
    );
    record(
        inputs.manifest_digest == fixture.manifest_digest,
        "dataset.manifest_digest",
        inputs.manifest_digest.clone(),
        fixture.manifest_digest.clone(),
    );
    record(
        inputs.recording_digests == fixture.digest_index.recordings,
        "dataset.recording_digests",
        "different".to_string(),
        "canonical digests".to_string(),
    );
    let canonical_order = fixture
        .manifest
        .tasks
        .iter()
        .map(|task| task.identity.clone())
        .collect::<Vec<_>>();
    record(
        inputs.task_order == canonical_order,
        "dataset.task_order",
        "different".to_string(),
        "canonical manifest order".to_string(),
    );
    record(
        inputs.workers == lock.workers,
        "runtime.workers",
        inputs.workers.to_string(),
        lock.workers.to_string(),
    );
    record(
        inputs.worker_groups == lock.worker_groups,
        "runtime.worker_groups",
        inputs.worker_groups.to_string(),
        lock.worker_groups.to_string(),
    );
    record(
        inputs.active_traces == Some(1),
        "runtime.active_traces",
        inputs
            .active_traces
            .map_or_else(|| "uncapped".to_string(), |limit| limit.to_string()),
        "1".to_string(),
    );
    record(
        !inputs.allow_wrap,
        "dataset.allow_wrap",
        inputs.allow_wrap.to_string(),
        "false".to_string(),
    );
    record(
        !inputs.shuffle,
        "dataset.shuffle",
        inputs.shuffle.to_string(),
        "false".to_string(),
    );
    record(
        inputs.streaming,
        "endpoint.streaming",
        inputs.streaming.to_string(),
        "true".to_string(),
    );
    record(
        inputs.use_server_token_count,
        "endpoint.use_server_token_count",
        inputs.use_server_token_count.to_string(),
        "true".to_string(),
    );
    record(
        !inputs.input_truncation,
        "dataset.input_truncation",
        inputs.input_truncation.to_string(),
        "false".to_string(),
    );
    record(
        !inputs.sketch_metrics,
        "metrics.sketch",
        inputs.sketch_metrics.to_string(),
        "false".to_string(),
    );
    record(
        inputs.cache_isolation_mode == "first_message_prefix",
        "dataset.cache_isolation",
        inputs.cache_isolation_mode.clone(),
        "first_message_prefix".to_string(),
    );
    record(
        inputs.execute_tools,
        "dataset.graph.execute_tools",
        inputs.execute_tools.to_string(),
        "true".to_string(),
    );
    record(
        inputs.pinch_image == lock.pinch_image,
        "dataset.graph.pinch_image",
        inputs.pinch_image.clone(),
        lock.pinch_image,
    );
    record(
        inputs.warmup,
        "dataset.graph.emit_warmup",
        inputs.warmup.to_string(),
        "true".to_string(),
    );
    record(
        inputs
            .hardware_description
            .as_deref()
            .is_some_and(|value| !value.trim().is_empty()),
        "metadata.hardware",
        inputs
            .hardware_description
            .clone()
            .unwrap_or_else(|| "<none>".to_string()),
        "non-empty".to_string(),
    );
    record(
        inputs.complete,
        "result.complete",
        inputs.complete.to_string(),
        "true".to_string(),
    );
    if inputs.virtual_clock {
        return Err(ScenarioLockError {
            violations: vec![ScenarioViolation {
                flag: "transport.clock".to_string(),
                current_value: "virtual".to_string(),
                required_value: "real".to_string(),
                message: "recorded-agent tools cannot run on a virtual clock".to_string(),
            }],
            bypassable: false,
        });
    }
    if inputs.resume && inputs.worker_groups > 1 {
        return Err(ScenarioLockError {
            violations: vec![ScenarioViolation {
                flag: "runtime.worker_groups".to_string(),
                current_value: inputs.worker_groups.to_string(),
                required_value: "1 when resume is enabled".to_string(),
                message: "recorded-agent resume does not support worker_groups > 1".to_string(),
            }],
            bypassable: false,
        });
    }
    if !violations.is_empty() && !inputs.unsafe_override {
        return Err(ScenarioLockError {
            violations,
            bypassable: true,
        });
    }
    let incomplete_reasons = if !inputs.complete {
        vec!["incomplete_replay".to_string()]
    } else {
        Vec::new()
    };
    let mut invalid_reasons = Vec::new();
    if !violations.is_empty() {
        invalid_reasons.extend(["unsafe_override".to_string(), "non_comparable".to_string()]);
        invalid_reasons.extend(violations.iter().map(|violation| violation.flag.clone()));
    }
    if !incomplete_reasons.is_empty() {
        invalid_reasons.extend(incomplete_reasons.clone());
    }
    Ok(ScenarioOutcome {
        scenario_name: Some("recorded-agent-default".to_string()),
        applied_locks: applied,
        violations,
        submission_valid: Some(invalid_reasons.is_empty()),
        submission_invalid_reasons: invalid_reasons,
        complete: Some(inputs.complete),
        incomplete_reasons,
    })
}

/// Env var carrying the context-overflow substring allowlist.
///
/// @env type: JSON array of strings, or comma-separated list
/// @env default: [\"context length\",\"maximum context\",\"context_length_exceeded\",\"prompt is too long\",\"context length exceeded\",\"maximum context length\",\"`inputs` tokens + `max_new_tokens`\",\"model's context length\",\"input is too long for requested model\"]
/// @env description: Case-insensitive substring allowlist used to classify a context-overflow error response. Accepts a JSON array (canonical) or a comma-separated list (direct-engine compatibility). Unset falls back to the built-in default list; an explicitly empty value yields an empty list, disabling runtime context-overflow detection.
const CONTEXT_OVERFLOW_SUBSTRINGS_ENV: &str = "AIPERF_AGENTX_CONTEXT_OVERFLOW_SUBSTRINGS";

/// Default case-insensitive substring allowlist.
///
/// Harbor bf991e49/litellm provider payloads include the vLLM
/// `` `inputs` tokens + `max_new_tokens` `` and Bedrock-via-proxy
/// "input is too long for requested model" phrasings. Broader
/// "context length"/"maximum context" needles subsume the longer
/// context-length phrases; the explicit entries make coverage visible.
const DEFAULT_CONTEXT_OVERFLOW_SUBSTRINGS: [&str; 9] = [
    "context length",
    "maximum context",
    "context_length_exceeded",
    "prompt is too long",
    "context length exceeded",
    "maximum context length",
    "`inputs` tokens + `max_new_tokens`",
    "model's context length",
    "input is too long for requested model",
];

/// Parse a substring allowlist (pure, testable core of
/// [`context_overflow_substrings_from_environment`]).
///
/// JSON arrays are the canonical wire form. Comma-separated values remain
/// accepted for direct-engine compatibility. `None` falls back to
/// `DEFAULT_CONTEXT_OVERFLOW_SUBSTRINGS`, and `Some("")` disables detection.
fn parse_context_overflow_substrings(raw: Option<&str>) -> Vec<String> {
    match raw {
        Some(raw) => serde_json::from_str(raw).unwrap_or_else(|_| {
            raw.split(',')
                .map(str::trim)
                .filter(|substring| !substring.is_empty())
                .map(str::to_string)
                .collect()
        }),
        None => DEFAULT_CONTEXT_OVERFLOW_SUBSTRINGS
            .iter()
            .map(|substring| substring.to_string())
            .collect(),
    }
}

/// Resolve the context-overflow substring allowlist from the environment.
///
/// Reads the JSON list understood by Python from
/// `CONTEXT_OVERFLOW_SUBSTRINGS_ENV`, with comma-separated direct-engine
/// compatibility; unset falls back to `DEFAULT_CONTEXT_OVERFLOW_SUBSTRINGS`.
/// An explicitly empty value yields an empty list (disables runtime detection).
pub fn context_overflow_substrings_from_environment() -> Vec<String> {
    parse_context_overflow_substrings(
        aiperf_core::env::read_raw(CONTEXT_OVERFLOW_SUBSTRINGS_ENV)
            .ok()
            .flatten()
            .as_deref(),
    )
}

/// Classify whether an error response indicates a context-overflow (Python
/// `is_context_overflow_response`).
///
/// Case-insensitive substring match against (1) the raw body text and (2) the
/// OpenAI-style nested `error.message` field when the body parses as JSON.
/// Callers pre-filter to error responses and pre-decode bytes bodies. `None` /
/// empty body or empty allowlist → false.
pub fn is_context_overflow_response(body: Option<&str>, substrings: &[String]) -> bool {
    let text = match body {
        Some(t) if !t.is_empty() => t,
        _ => return false,
    };
    let needles: Vec<String> = substrings
        .iter()
        .filter(|s| !s.is_empty())
        .map(|s| s.to_lowercase())
        .collect();
    if needles.is_empty() {
        return false;
    }

    let lowered = text.to_lowercase();
    if needles.iter().any(|n| lowered.contains(n)) {
        return true;
    }

    if let Some(msg) = extract_openai_error_message(text) {
        let nested = msg.to_lowercase();
        if needles.iter().any(|n| nested.contains(n)) {
            return true;
        }
    }
    false
}

/// Return the OpenAI-style `error.message` from a JSON body (Python
/// `_extract_openai_error_message`). Tolerates a string-shaped `error` field.
fn extract_openai_error_message(text: &str) -> Option<String> {
    let parsed: serde_json::Value = serde_json::from_str(text).ok()?;
    let obj = parsed.as_object()?;
    match obj.get("error") {
        Some(serde_json::Value::Object(err)) => err
            .get("message")
            .and_then(|m| m.as_str())
            .map(String::from),
        Some(serde_json::Value::String(s)) => Some(s.clone()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn subs() -> Vec<String> {
        vec!["context length".into(), "maximum context".into()]
    }

    /// The endpoint validator selects the AA fork's list-merge separator by the
    /// AgentPerf v2 scenario name; the two constants must not drift.
    #[test]
    fn endpoint_validator_scenario_name_matches_agentperf_v2() {
        assert_eq!(
            aiperf_core::config::model::config::AGENTPERF_V2_SCENARIO,
            AGENTPERF_V2_SCENARIO
        );
    }

    #[test]
    fn core_agentic_replay_lock_matches_the_scenario_registry() {
        use aiperf_core::model::report::agentx_provenance::{
            RECORDED_AGENT_DEFAULT_SCENARIO, scenario_locks_agentic_replay,
        };
        for name in [
            AGENTX_SCENARIO,
            AGENTX_PRESET_SCENARIO,
            RECORDED_AGENT_DEFAULT_SCENARIO,
            AGENTPERF_V2_SCENARIO,
        ] {
            assert!(get_scenario(name).is_some(), "{name} is registered");
            assert_eq!(
                scenario_locks_agentic_replay(Some(name)),
                scenario_drops_agentic_overflow_records(Some(name)),
                "{name}"
            );
        }
        for name in [None, Some("unknown-scenario")] {
            assert_eq!(
                scenario_locks_agentic_replay(name),
                scenario_drops_agentic_overflow_records(name)
            );
        }
    }

    #[test]
    fn invariant_lock_decisions() {
        // require_streaming: already on -> satisfied.
        assert_eq!(
            apply_require_true(true, false, "--streaming", "m"),
            LockResult::Satisfied
        );
        // unset -> apply default.
        assert_eq!(
            apply_require_true(false, false, "--streaming", "m"),
            LockResult::Applied
        );
        // explicitly off -> violation.
        assert!(matches!(
            apply_require_true(false, true, "--streaming", "m"),
            LockResult::Violated(_)
        ));
        // forbid_ignore_trace_delays: explicitly true -> violation.
        assert!(matches!(
            apply_forbid_true(true, true, "--ignore-trace-delays", "m"),
            LockResult::Violated(_)
        ));
        assert_eq!(
            apply_forbid_true(false, false, "x", "m"),
            LockResult::Satisfied
        );
        // loader allowlist.
        let allowed = vec!["weka_trace".to_string(), "weka_hf".to_string()];
        assert!(loader_allowed(Some("weka_trace"), &allowed));
        assert!(!loader_allowed(Some("mooncake_trace"), &allowed));
        assert!(!loader_allowed(None, &allowed));
    }

    #[test]
    fn mvp_scenario_registered() {
        let s = get_scenario("inferencex-agentx-mvp").unwrap();
        assert_eq!(s.timing_mode, "agentic_replay");
        assert!(s.require_streaming && s.require_ignore_eos);
        assert_eq!(s.min_benchmark_duration_seconds, 900);
        assert_eq!(s.require_cache_bust, Some(CacheBustTarget::FirstTurnPrefix));
        assert!(s.require_loader.contains(&"weka_trace".to_string()));
        assert!(s.require_loader.contains(&"mooncake_trace".to_string()));
        assert_eq!(s.inter_turn_delay_cap_seconds, None);
        assert_eq!(s.trace_idle_gap_cap_seconds, None);
        assert_eq!(s.system_idle_gap_cap_seconds, Some(10.0));
        assert!(s.forbid_inter_turn_delay_cap);
        assert_eq!(s.minimum_profile_metric_coverage_ratio, Some(0.95));

        let recorded = recorded_agent_default();
        assert_eq!(recorded.system_idle_gap_cap_seconds, None);
        assert!(!recorded.forbid_inter_turn_delay_cap);
        assert!(get_scenario("nope").is_none());
    }

    /// Generic and graph runs derive affinity by default. Executed agentic
    /// replay derives it only for AgentPerf v2; AgentX, recorded-agent,
    /// scenario-less and unknown-scenario replay omit the header.
    #[test]
    fn http_session_affinity_default_resolves_per_scenario() {
        for scenario in [
            None,
            Some(AGENTX_SCENARIO),
            Some(AGENTX_PRESET_SCENARIO),
            Some("recorded-agent-default"),
            Some(AGENTPERF_V2_SCENARIO),
            Some("nope"),
        ] {
            assert!(
                http_session_affinity_default(scenario, false),
                "{scenario:?} without agentic replay keeps the generic default"
            );
        }
        assert!(http_session_affinity_default(
            Some(AGENTPERF_V2_SCENARIO),
            true
        ));
        for scenario in [
            None,
            Some(AGENTX_SCENARIO),
            Some(AGENTX_PRESET_SCENARIO),
            Some("recorded-agent-default"),
            Some("nope"),
        ] {
            assert!(
                !http_session_affinity_default(scenario, true),
                "{scenario:?} agentic replay defaults to no affinity header"
            );
        }
    }

    /// Pins the oracle `AGENTPERF_V2` declaration field for field, including
    /// the `ScenarioSpec` defaults it leaves implicit.
    #[test]
    fn agentperf_v2_scenario_matches_the_oracle_declaration() {
        let spec = get_scenario(AGENTPERF_V2_SCENARIO).expect("agentperf-v2 is registered");
        assert_eq!(spec, agentperf_v2());
        assert_eq!(spec.name, "agentperf-v2");
        assert_eq!(spec.timing_mode, "agentic_replay");
        assert!(!spec.require_ignore_eos);
        assert!(!spec.require_use_think_time_only);
        assert!(spec.require_streaming);
        assert!(spec.forbid_ignore_trace_delays);
        assert!(spec.forbid_input_truncation);
        assert_eq!(spec.require_loader, ["agentperf_v2", "dag_jsonl"]);
        assert_eq!(spec.min_benchmark_duration_seconds, 1);
        assert_eq!(spec.default_benchmark_duration_seconds, Some(43_200));
        assert_eq!(spec.default_trajectory_start_min_ratio, Some(0.0));
        assert_eq!(spec.default_trajectory_start_max_ratio, Some(1.0));
        assert_eq!(spec.inter_turn_delay_cap_seconds, None);
        assert_eq!(spec.trace_idle_gap_cap_seconds, None);
        assert_eq!(spec.system_idle_gap_cap_seconds, None);
        assert!(!spec.forbid_inter_turn_delay_cap);
        assert_eq!(
            spec.require_cache_bust,
            Some(CacheBustTarget::FirstTurnPrefix)
        );
        assert_eq!(spec.minimum_profile_metric_coverage_ratio, None);
        assert_eq!(spec.recorded_agent, None);
        assert!(spec.agentic_replay_session_affinity);
        assert_eq!(spec.cli_defaults, ScenarioCliDefaults::default());
        assert!(spec.environment_defaults.is_empty());
        assert_eq!(
            spec.loop_rules,
            Some(LoopRules::new(900.0, 300.0, vec![16.0, 32.0, 64.0], 4_500.0).unwrap())
        );
        assert!(
            !aiperf_core::model::report::agentx_provenance::is_agentx_scenario(
                AGENTPERF_V2_SCENARIO
            )
        );
        assert!(scenario_drops_agentic_overflow_records(Some(
            AGENTPERF_V2_SCENARIO
        )));
        for other in [inferencex_agentx_mvp(), agentx(), recorded_agent_default()] {
            assert_eq!(other.loop_rules, None, "{}", other.name);
        }
    }

    #[test]
    fn only_loop_scenarios_are_loop_scenarios() {
        assert!(is_loop_scenario(Some(AGENTPERF_V2_SCENARIO)));
        assert!(!is_loop_scenario(Some("inferencex-agentx-mvp")));
        assert!(!is_loop_scenario(Some("no-such-scenario")));
        assert!(!is_loop_scenario(None));
    }

    #[test]
    fn loop_rules_reject_non_finite_and_out_of_range_values() {
        assert!(LoopRules::new(0.0, 0.0, vec![0.5], 0.001).is_ok());
        let cases = [
            (f64::NAN, 0.0, vec![1.0], 1.0, "burn_in_seconds"),
            (-1.0, 0.0, vec![1.0], 1.0, "burn_in_seconds"),
            (0.0, f64::INFINITY, vec![1.0], 1.0, "ramp_seconds"),
            (0.0, -0.5, vec![1.0], 1.0, "ramp_seconds"),
            (0.0, 0.0, vec![], 1.0, "set_hours"),
            (0.0, 0.0, vec![1.0, 0.0], 1.0, "set_hours"),
            (0.0, 0.0, vec![f64::NAN], 1.0, "set_hours"),
            (0.0, 0.0, vec![1.0], 0.0, "longest_pass_seconds"),
            (0.0, 0.0, vec![1.0], f64::INFINITY, "longest_pass_seconds"),
        ];
        for (burn_in, ramp, sets, longest, field) in cases {
            let error = LoopRules::new(burn_in, ramp, sets, longest).unwrap_err();
            assert!(error.to_string().contains(field), "{error}");
        }
    }

    /// The preset is the MVP plus exactly its named overrides: every lock, the
    /// loader allowlist and the 900-second minimum are inherited unchanged.
    #[test]
    fn agentx_preset_is_the_mvp_plus_its_named_overrides() {
        let mvp = inferencex_agentx_mvp();
        let preset = get_scenario(AGENTX_PRESET_SCENARIO).expect("agentx is registered");
        assert_eq!(preset, agentx());
        assert_ne!(preset.cli_defaults, ScenarioCliDefaults::default());
        assert_eq!(
            ScenarioSpec {
                name: mvp.name.clone(),
                default_benchmark_duration_seconds: mvp.default_benchmark_duration_seconds,
                default_trajectory_start_min_ratio: mvp.default_trajectory_start_min_ratio,
                default_trajectory_start_max_ratio: mvp.default_trajectory_start_max_ratio,
                cli_defaults: ScenarioCliDefaults::default(),
                environment_defaults: mvp.environment_defaults,
                ..preset
            },
            mvp
        );
        assert_eq!(
            recorded_agent_default().cli_defaults,
            ScenarioCliDefaults::default()
        );
    }

    #[test]
    fn agentx_environment_defaults_match_the_oracle() {
        assert_eq!(
            agentx().environment_defaults,
            [
                ScenarioEnvironmentDefault {
                    group: "DATASET",
                    key: "CONFIGURATION_TIMEOUT",
                    value: "1800.0",
                },
                ScenarioEnvironmentDefault {
                    group: "SERVICE",
                    key: "PROFILE_CONFIGURE_TIMEOUT",
                    value: "1800.0",
                },
                ScenarioEnvironmentDefault {
                    group: "UI",
                    key: "REALTIME_METRICS_ENABLED",
                    value: "True",
                },
                ScenarioEnvironmentDefault {
                    group: "HTTP",
                    key: "TCP_USER_TIMEOUT",
                    value: "900000",
                },
            ]
        );
        assert!(inferencex_agentx_mvp().environment_defaults.is_empty());
        assert!(recorded_agent_default().environment_defaults.is_empty());
    }

    /// Executed by `agentx_environment_defaults_reach_children_without_parent_mutation`
    /// in a grandchild, proving inheritance through a real process boundary.
    #[test]
    #[ignore = "run only as the exact-named grandchild of the inheritance test"]
    fn scenario_environment_child_probe() {
        assert_eq!(
            std::env::var("AIPERF_DATASET_CONFIGURATION_TIMEOUT").as_deref(),
            Ok("1800.0")
        );
        assert_eq!(
            std::env::var("AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT").as_deref(),
            Ok("1800.0")
        );
        assert_eq!(
            std::env::var("AIPERF_UI_REALTIME_METRICS_ENABLED").as_deref(),
            Ok("True")
        );
        assert_eq!(
            std::env::var("AIPERF_HTTP_TCP_USER_TIMEOUT").as_deref(),
            Ok("450000")
        );
    }

    #[test]
    fn agentx_environment_defaults_reach_children_without_parent_mutation() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::agentx_environment_defaults_reach_children_without_parent_mutation"
            ),
            &[
                ("AIPERF_DATASET_CONFIGURATION_TIMEOUT", None),
                ("AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT", None),
                ("AIPERF_UI_REALTIME_METRICS_ENABLED", None),
                ("AIPERF_HTTP_TCP_USER_TIMEOUT", Some("450000")),
            ],
        ) {
            return;
        }

        let outcome: Result<(), &str> = {
            let environment = ScenarioEnvironment::for_scenario(Some(AGENTX_PRESET_SCENARIO))
                .expect("registered environment defaults are valid");
            for name in [
                "AIPERF_DATASET_CONFIGURATION_TIMEOUT",
                "AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT",
                "AIPERF_UI_REALTIME_METRICS_ENABLED",
            ] {
                assert_eq!(
                    std::env::var_os(name),
                    None,
                    "resolving a run must not mutate the parent: {name}"
                );
            }
            assert_eq!(environment.realtime_metrics_default(), Some("True"));
            assert_eq!(
                std::env::var("AIPERF_HTTP_TCP_USER_TIMEOUT").as_deref(),
                Ok("450000"),
                "an explicit process value must remain untouched"
            );

            let mut command = std::process::Command::new(
                std::env::current_exe().expect("current test executable"),
            );
            command.args([
                "--exact",
                "agentx::scenario::tests::scenario_environment_child_probe",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ]);
            environment.apply_to(&mut command);
            let output = command
                .output()
                .expect("spawn environment-inheritance probe");
            assert!(
                output.status.success()
                    && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
                "grandchild must run exactly one inheritance probe: {}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            Err("finish run")
        };
        assert_eq!(outcome, Err("finish run"));
        for name in [
            "AIPERF_DATASET_CONFIGURATION_TIMEOUT",
            "AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT",
            "AIPERF_UI_REALTIME_METRICS_ENABLED",
        ] {
            assert_eq!(
                std::env::var_os(name),
                None,
                "error return leaked {name} into the parent"
            );
        }
        assert_eq!(
            std::env::var("AIPERF_HTTP_TCP_USER_TIMEOUT").as_deref(),
            Ok("450000"),
            "drop must not remove an explicitly supplied value"
        );
    }

    #[test]
    fn scenario_environment_rejects_unknown_keys_before_mutation() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::scenario_environment_rejects_unknown_keys_before_mutation"
            ),
            &[("AIPERF_DATASET_CONFIGURATION_TIMEOUT", None)],
        ) {
            return;
        }
        let error = ScenarioEnvironment::with_defaults(&[
            ScenarioEnvironmentDefault {
                group: "DATASET",
                key: "CONFIGURATION_TIMEOUT",
                value: "900",
            },
            ScenarioEnvironmentDefault {
                group: "HTTP",
                key: "tcp_keepidle",
                value: "90",
            },
        ])
        .expect_err("noncanonical keys must be refused");
        assert_eq!(
            error.to_string(),
            "Unknown environment setting: HTTP.tcp_keepidle"
        );
        assert_eq!(
            std::env::var_os("AIPERF_DATASET_CONFIGURATION_TIMEOUT"),
            None,
            "validation must finish before any child default is installed"
        );
    }

    #[test]
    fn scenario_environment_validates_mixed_explicit_and_default_values() {
        use aiperf_test_support::env_guard::EnvVarRestore;
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::scenario_environment_validates_mixed_explicit_and_default_values"
            ),
            &[
                ("AIPERF_DATASET_CONFIGURATION_TIMEOUT", None),
                ("AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT", None),
                ("AIPERF_UI_REALTIME_METRICS_ENABLED", None),
                ("AIPERF_HTTP_TCP_USER_TIMEOUT", None),
            ],
        ) {
            return;
        }

        {
            let _explicit = EnvVarRestore::set("AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT", "1");
            let error = ScenarioEnvironment::for_scenario(Some(AGENTX_PRESET_SCENARIO))
                .expect_err("service=1 conflicts with the default dataset=1800");
            assert!(
                error.to_string().contains(
                    "must be greater than or equal to AIPERF_DATASET_CONFIGURATION_TIMEOUT"
                ),
                "{error}"
            );
        }
        {
            let _explicit = EnvVarRestore::set("AIPERF_DATASET_CONFIGURATION_TIMEOUT", "100000");
            ScenarioEnvironment::for_scenario(Some(AGENTX_PRESET_SCENARIO))
                .expect_err("dataset=100000 conflicts with the default service=1800");
        }
        {
            let _explicit = EnvVarRestore::set("AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT", "bad");
            let error = ScenarioEnvironment::for_scenario(Some(AGENTX_PRESET_SCENARIO))
                .expect_err("a malformed explicit timeout must be rejected");
            assert!(error.to_string().contains("1..=100000 seconds"), "{error}");
        }
        {
            let _explicit = EnvVarRestore::set("AIPERF_HTTP_TCP_USER_TIMEOUT", "0");
            let error = ScenarioEnvironment::for_scenario(Some(AGENTX_PRESET_SCENARIO))
                .expect_err("an out-of-range explicit socket timeout must be rejected");
            assert!(
                error
                    .to_string()
                    .contains("must be an integer in 1..=1000000"),
                "{error}"
            );
        }
        {
            let _explicit = EnvVarRestore::set("AIPERF_UI_REALTIME_METRICS_ENABLED", "maybe");
            ScenarioEnvironment::for_scenario(Some(AGENTX_PRESET_SCENARIO))
                .expect_err("an invalid explicit boolean must be rejected");
        }
        for name in [
            "AIPERF_DATASET_CONFIGURATION_TIMEOUT",
            "AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT",
            "AIPERF_UI_REALTIME_METRICS_ENABLED",
            "AIPERF_HTTP_TCP_USER_TIMEOUT",
        ] {
            assert_eq!(std::env::var_os(name), None, "validation mutated {name}");
        }
    }

    #[test]
    fn only_agentic_replay_scenarios_drop_context_overflow_records() {
        assert!(scenario_drops_agentic_overflow_records(Some(
            "inferencex-agentx-mvp"
        )));
        assert!(scenario_drops_agentic_overflow_records(Some(
            "recorded-agent-default"
        )));
        assert!(!scenario_drops_agentic_overflow_records(None));
        assert!(!scenario_drops_agentic_overflow_records(Some(
            "no-such-scenario"
        )));
    }

    #[test]
    fn matches_raw_body_case_insensitive() {
        assert!(is_context_overflow_response(
            Some("Error: Maximum Context exceeded"),
            &subs()
        ));
    }

    #[test]
    fn matches_openai_error_message() {
        let body =
            r#"{"error": {"message": "This model's maximum context length is 8192 tokens"}}"#;
        assert!(is_context_overflow_response(Some(body), &subs()));
    }

    #[test]
    fn string_error_field_is_used() {
        let body = r#"{"error": "maximum context reached"}"#;
        assert!(is_context_overflow_response(Some(body), &subs()));
    }

    #[test]
    fn no_match_and_empty_cases() {
        assert!(!is_context_overflow_response(
            Some("rate limit exceeded"),
            &subs()
        ));
        assert!(!is_context_overflow_response(None, &subs()));
        assert!(!is_context_overflow_response(Some(""), &subs()));
        assert!(!is_context_overflow_response(Some("context length"), &[]));
    }

    #[test]
    fn default_allowlist_covers_the_litellm_provider_phrases() {
        // Harbor bf991e49/litellm provider-error phrases include the vLLM and
        // Bedrock-via-proxy spellings.
        let subs = parse_context_overflow_substrings(None);
        for body in [
            "Error code: 400 - {'error': {'message': 'context length exceeded'}}",
            "context_length_exceeded",
            "This model's maximum context length is 4096 tokens.",
            "Input validation error: `inputs` tokens + `max_new_tokens` must be <= 4096 tokens. Given: 4500 `inputs` tokens and 100 `max_new_tokens`",
            "this exceeds the model's context length",
            "prompt is too long",
            "ValidationException: The input is too long for requested model",
        ] {
            assert!(
                is_context_overflow_response(Some(body), &subs),
                "the default allowlist classifies the litellm phrase: {body}"
            );
        }
    }

    #[test]
    fn substrings_parse_python_json_comma_compatibility_and_empty() {
        // An unset value selects the complete built-in Harbor bf991e49/litellm phrase set.
        assert_eq!(
            parse_context_overflow_substrings(None),
            DEFAULT_CONTEXT_OVERFLOW_SUBSTRINGS
                .iter()
                .map(|substring| substring.to_string())
                .collect::<Vec<_>>()
        );
        // JSON is the list-valued setting wire format used by Python.
        assert_eq!(
            parse_context_overflow_substrings(Some(r#"["foo", "bar,baz"]"#)),
            vec!["foo".to_string(), "bar,baz".to_string()]
        );
        // Comma-separated direct-engine compatibility remains accepted.
        assert_eq!(
            parse_context_overflow_substrings(Some(" foo , bar ,,baz")),
            vec!["foo".to_string(), "bar".to_string(), "baz".to_string()]
        );
        // Explicitly empty -> empty list (disables detection), matching Python.
        assert_eq!(
            parse_context_overflow_substrings(Some("")),
            Vec::<String>::new()
        );
    }

    /// Serializes the `AIPERF_AGENTX_CONTEXT_OVERFLOW_SUBSTRINGS`-mutating
    /// tests.
    static CONTEXT_OVERFLOW_SUBSTRINGS_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn unset_falls_back_to_the_default_allowlist() {
        let _guard = CONTEXT_OVERFLOW_SUBSTRINGS_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe { std::env::remove_var(CONTEXT_OVERFLOW_SUBSTRINGS_ENV) };
        assert_eq!(
            context_overflow_substrings_from_environment(),
            DEFAULT_CONTEXT_OVERFLOW_SUBSTRINGS
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn json_array_value_is_parsed() {
        let _guard = CONTEXT_OVERFLOW_SUBSTRINGS_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe { std::env::set_var(CONTEXT_OVERFLOW_SUBSTRINGS_ENV, r#"["custom overflow"]"#) };
        assert_eq!(
            context_overflow_substrings_from_environment(),
            vec!["custom overflow".to_string()]
        );
        unsafe { std::env::remove_var(CONTEXT_OVERFLOW_SUBSTRINGS_ENV) };
    }

    #[test]
    fn empty_value_disables_detection() {
        let _guard = CONTEXT_OVERFLOW_SUBSTRINGS_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe { std::env::set_var(CONTEXT_OVERFLOW_SUBSTRINGS_ENV, "") };
        assert_eq!(
            context_overflow_substrings_from_environment(),
            Vec::<String>::new()
        );
        unsafe { std::env::remove_var(CONTEXT_OVERFLOW_SUBSTRINGS_ENV) };
    }
}
