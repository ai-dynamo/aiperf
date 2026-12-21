// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Phase list-owner authoring: the Config v2 phase value grammars and the
//! phase item lowering.

use std::collections::BTreeMap;
use std::path::PathBuf;

use aiperf_core::canonical_options;
use aiperf_core::config::model::phase::{
    AdaptiveScale, Cancellation, Phase, PhaseKind, PhaseRole, PhaseSessions, Ramp, SlaFilter,
    infer_phase_role, reserved_phase_role,
};
use aiperf_core::config::model::rate_series::{RateSeries, RateSeriesPoint};
use aiperf_macros::ConfigDecodeKeys;
use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::Deserialize;
use serde_json::Value;

use aiperf_core::config::authoring::value::AuthoredValue;

use crate::resolve::options::canonical_plan::{
    PhaseOverlay, PhaseSelector, SelectedPhaseOverlay, default_phase,
};
use crate::resolve::options::config::shapes::{OneOrMany, default_true};
use crate::resolve::options::config::values::{
    linear_ramp, phase_concurrency, resolve_config_rate_series,
};

/// Authored `rateSeries` forms: the oracle's
/// `RateSeriesConfig.normalize_shorthand`
/// accepts a bare path string, a bare points list, or the object form
/// `{path}` / `{points}` structured form defined by the v2 schema.
#[derive(Clone, Debug)]
pub enum ConfigRateSeries {
    /// `rateSeries: path/to/series.json` (string shorthand).
    Path(PathBuf),
    /// `rateSeries: [{timeS: 0, qps: 10}, ...]` (bare list shorthand).
    Points(Vec<RateSeriesPoint>),
    /// `rateSeries: {path: ...}` or `{points: [...]}`; the members are
    /// mutually exclusive (an explicit empty `points: []` behaves as
    /// absent, matching the oracle's `if self.points:` truthiness), and
    /// unknown members refuse AT DECODE with the member named (the
    /// oracle's RateSeriesConfig is extra="forbid").
    Structured {
        path: Option<PathBuf>,
        points: Option<Vec<RateSeriesPoint>>,
    },
}

/// The object form's strict decode shape: `deny_unknown_fields`
/// so an unknown member errors with its name instead of collapsing into a
/// one-size-fits-all message.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ConfigRateSeriesObject {
    pub(crate) path: Option<PathBuf>,
    #[serde(default)]
    pub(crate) points: Option<Vec<RateSeriesPoint>>,
}

/// Normalize the positional `[time_s, qps]` pair shorthand to the structured
/// point object before the typed decode. The pair forms
/// (`rate_series: [[0, 1000], [1, 2000]]`, `{points: [[0, 1000], ...]}`) are
/// accepted authoring. This explicit normalization supplies positional
/// struct-from-sequence handling for the lax tree decode. Non-pair elements pass through unchanged so object members
/// and their decode errors keep the authored shape and field names.
fn normalize_pair_points(points: Vec<Value>) -> Vec<Value> {
    points
        .into_iter()
        .map(|point| match point {
            Value::Array(pair) => match <[Value; 2]>::try_from(pair) {
                Ok([time_s, qps]) => Value::Object(serde_json::Map::from_iter([
                    ("time_s".to_owned(), time_s),
                    ("qps".to_owned(), qps),
                ])),
                Err(pair) => Value::Array(pair),
            },
            point => point,
        })
        .collect()
}

impl<'de> Deserialize<'de> for ConfigRateSeries {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        // Shape-dispatch on the buffered value so
        // point-level errors (unknown member, bad scalar type, duplicate
        // timeS/time_s) surface naming the field — serde_path_to_error
        // carries the inner path (`points.0.qps: invalid type …`). The
        // untagged variant order collapsed every one of them into "data
        // did not match any variant of untagged enum ConfigRateSeries",
        // cutting against the actionable-error goal. The buffer is
        // JSON-shaped by construction (rateSeries content is
        // strings/numbers/lists/maps).
        let value = Value::deserialize(deserializer)?;
        match value {
            Value::String(path) => Ok(ConfigRateSeries::Path(PathBuf::from(path))),
            Value::Array(points) => {
                // The buffered value re-enters the authoring tree so the
                // point leaves (`time_s`, `qps`) decode with the same
                // pydantic-lax scalar coercion as every other Config-v2 leaf;
                // the tracked inner path is unchanged.
                let points: Vec<RateSeriesPoint> = crate::resolve::options::config::yaml_value::decode_tree(
                    &crate::resolve::options::config::yaml_value::ConfigYamlValue::from_plain_value(Value::Array(
                        normalize_pair_points(points),
                    )),
                )
                .map_err(serde::de::Error::custom)?;
                Ok(ConfigRateSeries::Points(points))
            }
            Value::Object(mut map) => {
                if let Some(Value::Array(points)) = map.get_mut("points") {
                    *points = normalize_pair_points(std::mem::take(points));
                }
                let object: ConfigRateSeriesObject = crate::resolve::options::config::yaml_value::decode_tree(
                    &crate::resolve::options::config::yaml_value::ConfigYamlValue::from_plain_value(Value::Object(
                        map,
                    )),
                )
                .map_err(serde::de::Error::custom)?;
                Ok(ConfigRateSeries::Structured {
                    path: object.path,
                    points: object.points,
                })
            }
            other => Err(serde::de::Error::custom(format!(
                // The wrapping decoder already prefixes the field path
                // ("rateSeries: …") — keep the field name out of the
                // message so it does not double.
                "must be a path string, a points list, or an object with \
                 path/points members; got {other}"
            ))),
        }
    }
}

canonical_options! {
    owner = phase;
    options_root = crate::resolve::options;
    decode_surface = crate::resolve::options::option_surface;

    /// Stable item name; the reserved names `warmup` and `profiling` pin their role.
    #[option(
        yaml(canonical = "name"),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
    )]
    name: String;

    /// Semantic role; inferred from a reserved name or the `warmup:`/`profiling:` placement.
    #[option(
        yaml(canonical = "kind"),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
    )]
    kind: PhaseRole;

    /// Phase type discriminant, including rate-controlled clustered arrivals.
    #[option(
        yaml(canonical = "type"),
        validate = accept_phase_value,
        absence = default(default_config_phase_type),
        auto = forbidden,
    )]
    phase_type: String;

    /// Concurrency (the concurrency type) or the concurrency cap (every other type).
    #[option(
        cli(
            long = "concurrency",
            selector = profiling,
            heading = "Load",
            order = 2,
            field = Vec<u32>,
            value_delimiter = ',',
            pack = first_value,
            help = "Number of concurrent requests to maintain",
        ),
        cli(
            long = "warmup-concurrency",
            selector = warmup,
            heading = "Load",
            order = 7,
            help = "The concurrency value to use for the warmup phase",
        ),
        yaml(canonical = "concurrency"),
        validate = validate_positive_phase_count,
        absence = derived(lower_phase_item),
        auto = forbidden,
        wire = "concurrency",
    )]
    concurrency: u32;

    /// Prefill concurrency limit.
    #[option(
        cli(
            long = "warmup-prefill-concurrency",
            selector = warmup,
            heading = "Load",
            order = 8,
            help = "The prefill concurrency value to use for the warmup phase",
        ),
        cli(
            long = "prefill-concurrency",
            selector = profiling,
            heading = "Load",
            order = 23,
            field = Vec<u32>,
            value_delimiter = ',',
            pack = first_value,
            help = "Max concurrent requests waiting for first token (prefill phase)",
        ),
        yaml(canonical = "prefill_concurrency"),
        validate = validate_positive_phase_count,
        absence = derived(lower_phase_item),
        auto = forbidden,
        wire = "prefill_concurrency",
    )]
    prefill_concurrency: u32;

    /// Request rate of a rate-controlled type.
    #[option(
        cli(
            long = "warmup-request-rate",
            selector = warmup,
            heading = "Load",
            order = 9,
            cli_implied = ["type", "smoothness", "concurrency"],
            help = "The request rate to use for the warmup phase",
        ),
        cli(
            long = "request-rate",
            selector = profiling,
            heading = "Load",
            order = 17,
            field = Vec<f64>,
            value_delimiter = ',',
            pack = first_value,
            cli_implied = ["rate_series"],
            help = "Target request rate in requests per second",
        ),
        yaml(canonical = "rate"),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
        wire = "rate",
    )]
    rate: f64;

    /// User count of a user_centric phase.
    #[option(
        cli(
            long = "num-users",
            selector = profiling,
            heading = "Load",
            order = 22,
            field = Vec<u32>,
            value_delimiter = ',',
            pack = first_value,
            help = "The number of initial users to use for --user-centric-rate mode",
        ),
        yaml(canonical = "users"),
        validate = validate_positive_phase_count,
        absence = derived(lower_phase_item),
        auto = forbidden,
    )]
    users: u32;

    /// Piecewise rate schedule of a rate-controlled type.
    #[option(
        cli(
            long = "request-rate-series",
            selector = profiling,
            heading = "Load",
            order = 18,
            field = PathBuf,
            pack = ConfigRateSeries::Path,
            help = "JSON file containing request-rate points for piecewise-linear request-rate control",
        ),
        yaml(canonical = "rate_series"),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
        wire = "rate_series",
    )]
    rate_series: ConfigRateSeries;

    /// Gamma arrival smoothness.
    #[option(
        cli(
            long = "arrival-smoothness",
            selector = profiling,
            heading = "Load",
            order = 20,
            visible_aliases = ["vllm-burstiness"],
            help = "Smoothness parameter for gamma distribution arrivals (--arrival-pattern gamma)",
        ),
        yaml(canonical = "smoothness"),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
    )]
    smoothness: f64;

    /// Mean number of arrivals per temporal cluster.
    #[option(
        cli(long = "arrival-cluster-size", selector = profiling, heading = "Load", order = 40,
            help = "Mean cluster size for neyman_scott or bartlett_lewis arrivals (default 10)"),
        cli(long = "warmup-arrival-cluster-size", selector = warmup, heading = "Load", order = 41,
            help = "Warmup mean cluster size for neyman_scott or bartlett_lewis arrivals"),
        yaml(canonical = "cluster_size"),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
    )]
    cluster_size: f64;

    /// Temporal cluster span in seconds.
    #[option(
        cli(long = "arrival-cluster-span", selector = profiling, heading = "Load", order = 42,
            help = "Cluster span in seconds for neyman_scott or bartlett_lewis arrivals (default 1)"),
        cli(long = "warmup-arrival-cluster-span", selector = warmup, heading = "Load", order = 43,
            help = "Warmup cluster span in seconds"),
        yaml(canonical = "cluster_span"),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
    )]
    cluster_span: f64;

    /// Shape of the Cox gamma-distributed intensity multiplier.
    #[option(
        cli(long = "arrival-intensity-shape", selector = profiling, heading = "Load", order = 44,
            help = "Cox intensity gamma shape (default 1)"),
        cli(long = "warmup-arrival-intensity-shape", selector = warmup, heading = "Load", order = 45,
            help = "Warmup Cox intensity gamma shape"),
        yaml(canonical = "intensity_shape"),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
    )]
    intensity_shape: f64;

    /// Interval between Cox intensity redraws in seconds.
    #[option(
        cli(long = "arrival-intensity-interval", selector = profiling, heading = "Load", order = 46,
            help = "Cox intensity redraw interval in seconds (default 1)"),
        cli(long = "warmup-arrival-intensity-interval", selector = warmup, heading = "Load", order = 47,
            help = "Warmup Cox intensity redraw interval in seconds"),
        yaml(canonical = "intensity_interval"),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
    )]
    intensity_interval: f64;

    /// Fixed-schedule automatic start offset (default true).
    #[option(
        cli(
            long = "fixed-schedule-auto-offset",
            selector = profiling,
            heading = "Load",
            order = 34,
            shape = optional_value,
            help = "Automatically normalize timestamps in fixed schedule by shifting all timestamps so the first timestamp becomes 0",
        ),
        yaml(canonical = "auto_offset"),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
    )]
    auto_offset: bool;

    /// Fixed-schedule start offset.
    #[option(
        cli(
            long = "fixed-schedule-start-offset",
            selector = profiling,
            heading = "Load",
            order = 35,
            allow_hyphen_values = true,
            help = "Start offset in milliseconds for fixed schedule replay",
        ),
        yaml(canonical = "start_offset"),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
    )]
    start_offset: i64;

    /// Fixed-schedule end offset.
    #[option(
        cli(
            long = "fixed-schedule-end-offset",
            selector = profiling,
            heading = "Load",
            order = 36,
            allow_hyphen_values = true,
            help = "End offset in milliseconds for fixed schedule replay",
        ),
        yaml(canonical = "end_offset"),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
    )]
    end_offset: i64;

    /// Request-count stop bound.
    #[option(
        cli(
            long = "request-count",
            selector = profiling,
            heading = "Load",
            order = 1,
            visible_aliases = ["num-requests"],
            field = Vec<u64>,
            value_delimiter = ',',
            pack = first_value,
            help = "The maximum number of requests to send; also the row cap for a streaming public dataset. Without a stop, suite datasets default to one full pass (docs/benchmark-modes/timing-modes-reference.md)",
        ),
        cli(
            long = "warmup-request-count",
            selector = warmup,
            heading = "Load",
            order = 3,
            visible_aliases = ["num-warmup-requests"],
            help = "The maximum number of warmup requests to send before benchmarking",
        ),
        yaml(canonical = "requests"),
        validate = validate_positive_phase_count,
        absence = derived(lower_phase_item),
        auto = forbidden,
        wire = "requests",
    )]
    requests: u64;

    /// Session-count stop bound.
    #[option(
        cli(
            long = "num-warmup-sessions",
            selector = warmup,
            heading = "Load",
            order = 6,
            field = u64,
            pack = phase_sessions_from_u64,
            help = "The number of sessions to use for the warmup phase",
        ),
        cli(
            long = "num-conversations",
            selector = profiling,
            heading = "Input",
            order = 37,
            visible_aliases = ["num-sessions", "conversation-num"],
            field = Vec<u32>,
            value_delimiter = ',',
            pack = first_session_count,
            cli_implied = ["requests"],
            help = "The total number of conversations to issue during benchmarking, including from ordinary file datasets. When --num-dataset-entries is not explicitly set, also sizes synthetic and random_pool datasets and limits file-backed Weka source selection; --num-dataset-entries takes precedence over this fallback. Generated conversations can be reused until benchmarking is complete. Pass a comma-separated list (e.g. --num-conversations 50,100,200) to sweep over session-bounded run lengths; the list becomes a sweep on phases.profiling.sessions",
        ),
        yaml(canonical = "sessions", deserialize_with = decode_phase_sessions),
        validate = validate_phase_sessions,
        absence = derived(lower_phase_item),
        auto = forbidden,
        wire = "sessions",
    )]
    sessions: PhaseSessions;

    /// Duration stop bound (seconds or a duration literal).
    #[option(
        cli(
            long = "warmup-duration",
            selector = warmup,
            heading = "Load",
            order = 4,
            field = f64,
            pack = duration_seconds,
            help = "The maximum duration in seconds for the warmup phase",
        ),
        cli(
            long = "benchmark-duration",
            selector = profiling,
            heading = "Load",
            order = 28,
            field = Vec<f64>,
            value_delimiter = ',',
            pack = first_duration_seconds,
            cli_implied = ["grace_period", "requests"],
            help = "Maximum benchmark runtime in seconds; on a streaming public dataset it removes the implied request-count row cap",
        ),
        yaml(canonical = "duration"),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
        wire = "duration",
    )]
    duration: ConfigDuration;

    /// Drain window after a duration-bounded phase.
    #[option(
        cli(
            long = "warmup-grace-period",
            selector = warmup,
            heading = "Load",
            order = 11,
            field = f64,
            pack = duration_seconds,
            cli_implied = ["grace_period"],
            help = "The grace period in seconds to wait for responses after warmup phase ends",
        ),
        cli(
            long = "benchmark-grace-period",
            selector = profiling,
            heading = "Load",
            order = 29,
            field = f64,
            pack = duration_seconds,
            help = "The grace period in seconds to wait for responses after benchmark duration ends",
        ),
        yaml(canonical = "grace_period"),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
    )]
    grace_period: ConfigDuration;

    /// Concurrency ramp.
    #[option(
        cli(
            long = "warmup-concurrency-ramp-duration",
            selector = warmup,
            heading = "Load",
            order = 12,
            field = f64,
            pack = linear_ramp_seconds,
            help = "Duration in seconds to ramp warmup session concurrency from 1 to target",
        ),
        cli(
            long = "concurrency-ramp-duration",
            selector = profiling,
            heading = "Load",
            order = 24,
            field = f64,
            pack = linear_ramp_seconds,
            help = "Duration in seconds to ramp session concurrency from 1 to target",
        ),
        yaml(canonical = "concurrency_ramp"),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
        wire = "concurrency_ramp",
    )]
    concurrency_ramp: ConfigRamp;

    /// Prefill concurrency ramp.
    #[option(
        cli(
            long = "warmup-prefill-concurrency-ramp-duration",
            selector = warmup,
            heading = "Load",
            order = 13,
            field = f64,
            pack = linear_ramp_seconds,
            help = "Duration in seconds to ramp warmup prefill concurrency from 1 to target",
        ),
        cli(
            long = "prefill-concurrency-ramp-duration",
            selector = profiling,
            heading = "Load",
            order = 25,
            field = f64,
            pack = linear_ramp_seconds,
            help = "Duration in seconds to ramp prefill concurrency from 1 to target",
        ),
        yaml(canonical = "prefill_ramp"),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
        wire = "prefill_ramp",
    )]
    prefill_ramp: ConfigRamp;

    /// Request rate ramp.
    #[option(
        cli(
            long = "warmup-request-rate-ramp-duration",
            selector = warmup,
            heading = "Load",
            order = 14,
            field = f64,
            pack = linear_ramp_seconds,
            help = "Duration in seconds to ramp warmup request rate from a proportional minimum to target",
        ),
        cli(
            long = "request-rate-ramp-duration",
            selector = profiling,
            heading = "Load",
            order = 26,
            field = f64,
            pack = linear_ramp_seconds,
            help = "Duration in seconds to ramp request rate from a proportional minimum to target",
        ),
        yaml(canonical = "rate_ramp"),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
        wire = "rate_ramp",
    )]
    rate_ramp: ConfigRamp;

    /// Failed-request fraction that aborts the phase.
    #[option(
        cli(
            long = "failed-request-threshold",
            selector = profiling,
            heading = "Load",
            order = 27,
            help = "Abort early when failed_records / total_records exceeds this ratio (0..=1, e.g. 0.1). Opt in to fail a mixed-success run after a server outage; otherwise connect failures back off and the existing exit policy is retained",
        ),
        yaml(canonical = "failed_request_threshold"),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
        wire = "failed_request_threshold",
    )]
    failed_request_threshold: f64;

    /// Agentic cache warmup duration.
    #[option(
        cli(
            long = "agentic-cache-warmup-duration",
            selector = profiling,
            heading = "Load",
            order = 15,
            help = "Additional agentic replay warmup duration in seconds",
        ),
        yaml(canonical = "agentic_cache_warmup_duration"),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
        wire = "agentic_cache_warmup_duration",
    )]
    agentic_cache_warmup_duration: f64;

    /// Agentic warmup grace period.
    #[option(
        cli(
            long = "agentic-warmup-grace-period",
            selector = profiling,
            heading = "Load",
            order = 16,
            help = "AGENTIC_REPLAY only: grace period in seconds the auto-synthesized warmup barrier waits for in-flight priming requests after the warmup burst sends",
        ),
        yaml(canonical = "agentic_warmup_grace_period"),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
        wire = "agentic_warmup_grace_period",
    )]
    agentic_warmup_grace_period: f64;

    /// Seamless transition from the previous phase (never on the first phase).
    #[option(
        yaml(canonical = "seamless"),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
    )]
    seamless: bool;

    /// Agentic trajectory start window lower bound; hoisted to run level.
    #[option(
        yaml(canonical = "trajectory_start_min_ratio"),
        validate = accept_phase_value,
        absence = derived(PhaseAgenticKnobs::collect),
        auto = forbidden,
    )]
    trajectory_start_min_ratio: f64;

    /// Agentic trajectory start window upper bound; hoisted to run level.
    #[option(
        yaml(canonical = "trajectory_start_max_ratio"),
        validate = accept_phase_value,
        absence = derived(PhaseAgenticKnobs::collect),
        auto = forbidden,
    )]
    trajectory_start_max_ratio: f64;

    /// Burst agentic phase starts; hoisted to run level.
    #[option(
        yaml(canonical = "burst_phase_starts"),
        validate = accept_phase_value,
        absence = derived(PhaseAgenticKnobs::collect),
        auto = forbidden,
    )]
    burst_phase_starts: bool;

    /// Opt-in finite agentic replay; hoisted to run level.
    #[option(
        yaml(canonical = "finite_replay"),
        validate = accept_phase_value,
        absence = derived(PhaseAgenticKnobs::collect),
        auto = forbidden,
    )]
    finite_replay: bool;

    /// Weka replay idle-gap cap; hoisted to run level.
    #[option(
        yaml(canonical = "system_idle_gap_cap_seconds"),
        validate = accept_phase_value,
        absence = derived(PhaseAgenticKnobs::collect),
        auto = forbidden,
    )]
    system_idle_gap_cap_seconds: f64;

    /// Timing mode (a scenario stamps it on profiling phases).
    #[option(
        yaml(canonical = "timing_mode"),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
    )]
    timing_mode: String;

    /// Agentic warmup requests per lane.
    #[option(
        cli(
            long = "warmup-requests-per-lane",
            selector = profiling,
            heading = "Load",
            order = 5,
            help = "Number of warmup requests issued per concurrency lane",
        ),
        yaml(canonical = "warmup_requests_per_lane"),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
        wire = "warmup_requests_per_lane",
    )]
    warmup_requests_per_lane: u32;

    /// Post-send request cancellation policy.
    #[option(
        yaml(canonical = "cancellation", deserialize_with = deserialize_cancellation),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
    )]
    cancellation: Cancellation;

    /// Exclude the phase from aggregate results (warmup: true, profiling: false).
    #[option(
        yaml(canonical = "exclude_from_results"),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
    )]
    exclude_from_results: bool;

    /// Adaptive concurrency scaling.
    #[option(
        yaml(canonical = "adaptive_scale"),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
    )]
    adaptive_scale: ConfigAdaptiveScale;

    /// Adaptive scaling SLA thresholds by metric and statistic.
    #[option(
        yaml(canonical = "sla", deserialize_with = deserialize_phase_sla),
        validate = accept_phase_value,
        absence = derived(lower_phase_item),
        auto = forbidden,
    )]
    sla: BTreeMap<String, BTreeMap<String, ConfigSlaThreshold>>;

    /// Arrival pattern of a rate-controlled phase (`poisson`, `gamma`,
    /// `constant`, `concurrency_burst`, `neyman_scott`, `bartlett_lewis`, or `cox`); the materializer resolves it
    /// into the phase `type`.
    #[option(
        cli(
            long = "arrival-pattern",
            selector = profiling,
            heading = "Load",
            order = 19,
            visible_aliases = ["request-rate-mode"],
            help = "Sets the arrival pattern for the load generated by AIPerf",
        ),
        cli(
            long = "warmup-arrival-pattern",
            selector = warmup,
            heading = "Load",
            order = 10,
            help = "Warmup arrival pattern: poisson, gamma, constant, concurrency_burst, neyman_scott, bartlett_lewis, or cox. Case-insensitive; dashes and underscores are equivalent. With a rate, concurrency_burst selects Poisson, not burst scheduling",
        ),
        validate = accept_phase_value,
        absence = derived(lower_cli_phases),
        auto = forbidden,
    )]
    arrival_pattern: String;

    /// User-centric request rate; implies the `user_centric` type.
    #[option(
        cli(
            long = "user-centric-rate",
            selector = profiling,
            heading = "Load",
            order = 21,
            help = "Enable user-centric rate limiting mode with the specified request rate (QPS)",
        ),
        validate = accept_phase_value,
        absence = derived(lower_cli_phases),
        auto = forbidden,
    )]
    user_centric_rate: f64;

    /// Cancellation rate (percent) of the CLI cancellation policy.
    #[option(
        cli(
            long = "request-cancellation-rate",
            selector = profiling,
            heading = "Load",
            order = 30,
            help = "Percentage (0-100) of requests to cancel for testing cancellation handling",
        ),
        validate = accept_phase_value,
        absence = derived(lower_cli_phases),
        auto = forbidden,
        wire = "cancellation",
    )]
    cancellation_rate: f64;

    /// Cancellation delay of the CLI cancellation policy (default 0).
    #[option(
        cli(
            long = "request-cancellation-delay",
            selector = profiling,
            heading = "Load",
            order = 31,
            help = "Seconds to wait after the request is fully sent before cancelling",
        ),
        validate = accept_phase_value,
        absence = derived(lower_cli_phases),
        auto = forbidden,
    )]
    cancellation_delay: f64;

    /// Fixed-schedule replay of the input dataset's timestamps; implies the
    /// `fixed_schedule` type. `--no-fixed-schedule` authors `false`, which
    /// suppresses the automatic promotion for timestamped traces.
    #[option(
        cli(
            long = "fixed-schedule",
            selector = profiling,
            heading = "Load",
            order = 32,
            shape = switch,
            help = "Run requests according to timestamps specified in the input dataset",
            negation = "no-fixed-schedule",
            negation_help = "Suppress the automatic switch to fixed-schedule mode for trace datasets that carry per-record timestamps; weka_trace is promoted by type instead, since its timing is nested per request and its input is usually a directory. For weka_trace and tracelab, --ignore-trace-delays and --use-think-time-only also suppress promotion. Not supported with --config; author the phase type in YAML instead",
        ),
        validate = accept_phase_value,
        absence = derived(lower_cli_phases),
        auto = forbidden,
    )]
    fixed_schedule: bool;
}

/// The base value of a sweepable list flag. The vector is never empty by
/// construction: clap's delimiter grammar yields at least one value per
/// authored occurrence, and the generator rewrites assign one-element
/// vectors.
#[expect(
    clippy::expect_used,
    reason = "invariant: list-flag producers (clap, generator rewrites) never author an empty vector"
)]
fn first_value<T: Copy>(values: Vec<T>) -> T {
    *values
        .first()
        .expect("list-flag producers (clap, generator rewrites) never author an empty vector")
}

fn duration_seconds(seconds: f64) -> ConfigDuration {
    ConfigDuration::Seconds(seconds)
}

fn first_duration_seconds(values: Vec<f64>) -> ConfigDuration {
    ConfigDuration::Seconds(first_value(values))
}

fn phase_sessions_from_u64(value: u64) -> PhaseSessions {
    PhaseSessions::Count(value)
}

fn first_session_count(values: Vec<u32>) -> PhaseSessions {
    phase_sessions_from_u64(u64::from(first_value(values)))
}

fn linear_ramp_seconds(seconds: f64) -> ConfigRamp {
    ConfigRamp::Number(seconds)
}

/// Adaptive-scaling SLA thresholds: metric tag → statistic → threshold.
pub(crate) type PhaseSla = BTreeMap<String, BTreeMap<String, ConfigSlaThreshold>>;

/// The phase SLA map rejects an explicit `null` exactly as the map field it
/// replaces did; omission stays absent.
fn deserialize_phase_sla<'de, D>(deserializer: D) -> Result<Option<PhaseSla>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    PhaseSla::deserialize(deserializer).map(Some)
}

/// Default authoring's omitted cancellation delay without weakening the strict
/// runner DTO: emitted cancellation policies always contain both fields.
fn deserialize_cancellation<'de, D>(deserializer: D) -> Result<Option<Cancellation>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct AuthoredCancellation {
        rate: f64,
        #[serde(default)]
        delay: f64,
    }
    Option::<AuthoredCancellation>::deserialize(deserializer).map(|authored| {
        authored.map(|policy| Cancellation {
            rate: policy.rate,
            delay: policy.delay,
        })
    })
}

/// Counts reject zero before lowering; omission remains distinct from zero.
fn validate_positive_phase_count<T: Copy + Into<u64>>(value: &T) -> Result<()> {
    anyhow::ensure!((*value).into() >= 1, "phase count must be >= 1");
    Ok(())
}

/// Decode Config-v2 authoring with the oracle's lax integer coercion, while
/// reserving the exact string `all` for a dataset-sized pass. Protocol-v2 uses
/// the strict [`PhaseSessions`] visitor instead; this adapter stays in the
/// authoring layer so no lower-level crate inherits a second lax parser.
fn decode_phase_sessions<'de, D>(deserializer: D) -> Result<Option<PhaseSessions>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Option::<Value>::deserialize(deserializer)?;
    let Some(value) = value else {
        return Ok(None);
    };
    if matches!(&value, Value::String(text) if text == "all") {
        return Ok(Some(PhaseSessions::All));
    }
    match crate::resolve::options::config::yaml_value::lax_int_value(&value) {
        Some(count) if count >= 1 => u64::try_from(count)
            .map(PhaseSessions::Count)
            .map(Some)
            .map_err(|_| {
                serde::de::Error::custom(format!(
                    "sessions must be an integer >= 1 or \"all\"; got {value}"
                ))
            }),
        Some(_) => Err(serde::de::Error::custom("phase count must be >= 1")),
        None => Err(serde::de::Error::custom(format!(
            "sessions must be an integer >= 1 or \"all\"; got {value}"
        ))),
    }
}

fn validate_phase_sessions(value: &PhaseSessions) -> Result<()> {
    anyhow::ensure!(
        value.count().is_none_or(|count| count >= 1),
        "phase count must be >= 1"
    );
    Ok(())
}

/// Remaining phase item values are validated together by [`lower_phase_item`].
fn accept_phase_value<T>(_: &T) -> Result<()> {
    Ok(())
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum ConfigRamp {
    Number(f64),
    Literal(String),
    Detailed(ConfigRampDetail),
}

#[derive(Clone, Debug, ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub struct ConfigRampDetail {
    pub(crate) duration: Value,
    #[serde(default)]
    pub(crate) strategy: Option<String>,
}

impl ConfigRamp {
    pub(crate) fn into_ramp(self, field: &str) -> Result<Ramp> {
        let (duration, strategy) = match self {
            Self::Number(duration) => (duration, "linear".to_owned()),
            Self::Literal(duration) => (
                parse_config_duration(&duration, field)?,
                "linear".to_owned(),
            ),
            Self::Detailed(detail) => {
                let duration = match detail.duration {
                    Value::Number(value) => value
                        .as_f64()
                        .with_context(|| format!("{field}.duration must be a finite number"))?,
                    Value::String(value) => parse_config_duration(&value, field)?,
                    _ => bail!("{field}.duration must be a number or duration literal"),
                };
                (
                    duration,
                    detail.strategy.unwrap_or_else(|| "linear".to_owned()),
                )
            }
        };
        ensure!(
            duration.is_finite() && duration > 0.0,
            "{field}.duration must be finite and positive"
        );
        // The oracle's ramp `strategy` is a `RampType` plugin enum, resolved
        // through `_missing_` (`_normalize_name`: lowercase, `-` -> `_`), so
        // the authored spelling is normalized before the closed-set check and
        // the canonical form is what reaches the wire.
        let strategy = aiperf_core::registry::registry_id::normalize_ident(&strategy);
        ensure!(
            matches!(strategy.as_str(), "linear" | "exponential" | "poisson"),
            "{field}.strategy must be linear, exponential, or poisson"
        );
        Ok(Ramp { duration, strategy })
    }
}

/// Parse a Config-v2 duration literal to seconds.
///
/// Mirrors Python's `_parse_duration`: a bare
/// number is seconds, otherwise `<number>[<ws>]<unit>` with a
/// case-insensitive unit. Native intentionally accepts a superset of the
/// oracle's anchored `\d+(\.\d+)?` grammar: the head is any `f64` literal
/// (`1e3`, `.5`, `5.`), and `ms` is kept for the ramp durations that always
/// had it. Non-finite or negative results are rejected by the call sites.
/// Every suffix is pure ASCII, so the case-insensitive tail match is done
/// on the original bytes — lowercasing could otherwise shift the cut off a
/// char boundary. `ms` must precede `s`; no other suffix pair overlaps.
pub(crate) fn parse_config_duration(value: &str, field: &str) -> Result<f64> {
    const UNITS: &[(&str, f64)] = &[
        ("ms", 0.001),
        ("sec", 1.0),
        ("min", 60.0),
        ("hour", 3600.0),
        ("hr", 3600.0),
        ("s", 1.0),
        ("m", 60.0),
        ("h", 3600.0),
    ];
    let value = value.trim();
    let (number, multiplier) = UNITS
        .iter()
        .find_map(|(suffix, multiplier)| {
            let start = value.len().checked_sub(suffix.len())?;
            value.as_bytes()[start..]
                .eq_ignore_ascii_case(suffix.as_bytes())
                .then(|| (value[..start].trim_end(), *multiplier))
        })
        .unwrap_or((value, 1.0));
    number
        .parse::<f64>()
        .with_context(|| format!("{field} has an invalid duration literal"))
        .map(|number| number * multiplier)
}

/// Config-v2 duration fields: bare seconds or a duration literal, matching
/// Python's `_normalize_duration`. The
/// canonical `slice_duration` declaration in
/// `crate::resolve::options::canonical_options::artifacts` names it as its external decode
/// type; the positivity rule stays in the hand fold.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum ConfigDuration {
    Seconds(f64),
    Literal(String),
}

impl ConfigDuration {
    pub(crate) fn to_seconds(&self, field: &str) -> Result<f64> {
        let seconds = match self {
            Self::Seconds(seconds) => *seconds,
            Self::Literal(literal) => parse_config_duration(literal, field)?,
        };
        // The protocol-v2 wire carries finite JSON numbers only, so the
        // Python oracle's `inf` acceptance cannot be honored here.
        ensure!(
            seconds.is_finite(),
            "{field} must be finite; native runs do not support infinite durations, use a large finite value"
        );
        Ok(seconds)
    }

    pub fn to_positive_seconds(&self, field: &str) -> Result<f64> {
        let seconds = self.to_seconds(field)?;
        ensure!(seconds > 0.0, "{field} must be positive");
        Ok(seconds)
    }

    pub(crate) fn to_non_negative_seconds(&self, field: &str) -> Result<f64> {
        let seconds = self.to_seconds(field)?;
        ensure!(seconds >= 0.0, "{field} must be non-negative");
        Ok(seconds)
    }
}

#[derive(Clone, Debug, ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub(crate) struct ConfigAdaptiveScale {
    #[serde(default = "default_true")]
    pub(crate) enabled: bool,
    #[serde(default, alias = "controlVariable")]
    pub(crate) control_variable: Option<String>,
    #[serde(default)]
    pub(crate) control: Option<ConfigAdaptiveControl>,
    #[serde(
        default,
        alias = "minConcurrency",
        alias = "controlMin",
        alias = "control_min"
    )]
    pub(crate) min_concurrency: Option<u64>,
    #[serde(
        default,
        alias = "maxConcurrency",
        alias = "max_concurrency",
        alias = "controlMax",
        alias = "control_max"
    )]
    pub(crate) maximum: Option<u64>,
    #[serde(alias = "assessmentPeriod", alias = "window")]
    pub(crate) assessment_period: f64,
    #[serde(alias = "minCompletedRequests")]
    pub(crate) min_completed_requests: u64,
    #[serde(alias = "sustainDuration")]
    pub(crate) sustain_duration: f64,
    pub(crate) strategy: ConfigAdaptiveStrategy,
}

#[derive(Clone, Debug, ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub(crate) struct ConfigAdaptiveControl {
    #[serde(default)]
    pub(crate) variable: Option<String>,
    #[serde(default)]
    pub(crate) min: Option<u64>,
    #[serde(default)]
    pub(crate) max: Option<u64>,
}

#[derive(Clone, Debug, ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub(crate) struct ConfigAdaptiveStrategy {
    #[serde(rename = "type")]
    pub(crate) strategy_type: String,
    #[serde(alias = "stepPolicy")]
    pub(crate) step_policy: String,
    #[serde(alias = "baseStep")]
    pub(crate) base_step: i64,
    #[serde(alias = "maxStepMultiplier")]
    pub(crate) max_step_multiplier: i64,
    #[serde(default, alias = "stepPercent")]
    pub(crate) step_percent: f64,
}

#[derive(Clone, Debug, ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub(crate) struct ConfigSlaThreshold {
    #[serde(default)]
    pub(crate) le: Option<f64>,
    #[serde(default)]
    pub(crate) ge: Option<f64>,
}

/// Explicit arrival-distribution inputs, kept optional until kind selection so
/// inapplicable authored parameters cannot silently disappear.
#[derive(Clone, Copy, Debug, Default)]
pub struct ArrivalParameters {
    pub(crate) cluster_size: Option<f64>,
    pub(crate) cluster_span: Option<f64>,
    pub(crate) intensity_shape: Option<f64>,
    pub(crate) intensity_interval: Option<f64>,
}

impl ArrivalParameters {
    fn from_item(item: &PartialPhase) -> Self {
        Self {
            cluster_size: item.cluster_size.explicit().copied(),
            cluster_span: item.cluster_span.explicit().copied(),
            intensity_shape: item.intensity_shape.explicit().copied(),
            intensity_interval: item.intensity_interval.explicit().copied(),
        }
    }

    pub(crate) fn from_kind(kind: &PhaseKind) -> Self {
        match kind {
            PhaseKind::NeymanScott {
                cluster_size,
                cluster_span,
                ..
            }
            | PhaseKind::BartlettLewis {
                cluster_size,
                cluster_span,
                ..
            } => Self {
                cluster_size: Some(*cluster_size),
                cluster_span: Some(*cluster_span),
                ..Self::default()
            },
            PhaseKind::Cox {
                intensity_shape,
                intensity_interval,
                ..
            } => Self {
                intensity_shape: Some(*intensity_shape),
                intensity_interval: Some(*intensity_interval),
                ..Self::default()
            },
            _ => Self::default(),
        }
    }

    /// Preserve same-family configured shape; warmup transitions must not
    /// silently discard shape owned by the configured phase. Validation waits
    /// until explicit overrides have merged into the target distribution.
    pub(crate) fn inherited(kind: &PhaseKind, pattern: &str, strict: bool) -> Self {
        let parameters = Self::from_kind(kind);
        let same_family = matches!(pattern, "neyman_scott" | "bartlett_lewis")
            && parameters.cluster_size.is_some()
            || pattern == "cox" && parameters.intensity_shape.is_some();
        if strict || same_family {
            parameters
        } else {
            Self::default()
        }
    }

    /// Merge explicit CLI leaves before validating the effective target shape.
    pub(crate) fn overridden_by(self, authored: Self) -> Self {
        Self {
            cluster_size: authored.cluster_size.or(self.cluster_size),
            cluster_span: authored.cluster_span.or(self.cluster_span),
            intensity_shape: authored.intensity_shape.or(self.intensity_shape),
            intensity_interval: authored.intensity_interval.or(self.intensity_interval),
        }
    }

    fn fill_missing(self, item: &mut PartialPhase) {
        for (field, value) in [
            (&mut item.cluster_size, self.cluster_size),
            (&mut item.cluster_span, self.cluster_span),
            (&mut item.intensity_shape, self.intensity_shape),
            (&mut item.intensity_interval, self.intensity_interval),
        ] {
            if field.explicit().is_none()
                && let Some(value) = value
            {
                *field = AuthoredValue::Explicit(value);
            }
        }
    }

    fn is_authored(self) -> bool {
        self.cluster_size.is_some()
            || self.cluster_span.is_some()
            || self.intensity_shape.is_some()
            || self.intensity_interval.is_some()
    }

    fn validate(self, pattern: &str) -> Result<()> {
        for (field, value, applies) in [
            (
                "cluster_size",
                self.cluster_size,
                matches!(pattern, "neyman_scott" | "bartlett_lewis"),
            ),
            (
                "cluster_span",
                self.cluster_span,
                matches!(pattern, "neyman_scott" | "bartlett_lewis"),
            ),
            ("intensity_shape", self.intensity_shape, pattern == "cox"),
            (
                "intensity_interval",
                self.intensity_interval,
                pattern == "cox",
            ),
        ] {
            ensure!(
                value.is_none() || applies,
                "{field} requires an applicable rate-controlled arrival phase; not supported on {pattern} phases"
            );
            ensure!(
                value.is_none_or(|value| value.is_finite() && value > 0.0),
                "{field} must be finite and greater than 0"
            );
        }
        ensure!(
            pattern != "bartlett_lewis" || self.cluster_size.is_none_or(|size| size >= 1.0),
            "bartlett_lewis cluster_size must be at least 1"
        );
        Ok(())
    }

    /// Apply only explicitly authored leaves, preserving configured siblings.
    pub(crate) fn apply(self, kind: &mut PhaseKind) -> Result<()> {
        let pattern = match kind {
            PhaseKind::NeymanScott { .. } => "neyman_scott",
            PhaseKind::BartlettLewis { .. } => "bartlett_lewis",
            PhaseKind::Cox { .. } => "cox",
            _ => "non-clustered",
        };
        self.validate(pattern)?;
        match kind {
            PhaseKind::NeymanScott {
                cluster_size,
                cluster_span,
                ..
            }
            | PhaseKind::BartlettLewis {
                cluster_size,
                cluster_span,
                ..
            } => {
                if let Some(value) = self.cluster_size {
                    *cluster_size = value;
                }
                if let Some(value) = self.cluster_span {
                    *cluster_span = value;
                }
            }
            PhaseKind::Cox {
                intensity_shape,
                intensity_interval,
                ..
            } => {
                if let Some(value) = self.intensity_shape {
                    *intensity_shape = value;
                }
                if let Some(value) = self.intensity_interval {
                    *intensity_interval = value;
                }
            }
            _ => {}
        }
        Ok(())
    }
}

/// Assemble a rate-controlled distribution with core-owned defaults. Callers
/// decide whether configured parameters are inherited or pruned on a type edit.
pub(crate) fn arrival_kind(
    pattern: &str,
    rate: f64,
    concurrency: Option<u32>,
    smoothness: Option<f64>,
    parameters: ArrivalParameters,
) -> Result<PhaseKind> {
    use aiperf_core::config::model::phase::{
        default_cluster_size, default_cluster_span, default_intensity_interval,
        default_intensity_shape,
    };
    parameters.validate(pattern)?;
    Ok(match pattern {
        "poisson" | "concurrency_burst" => PhaseKind::Poisson { rate, concurrency },
        "gamma" => PhaseKind::Gamma {
            rate,
            concurrency,
            smoothness,
        },
        "constant" => PhaseKind::Constant { rate, concurrency },
        "neyman_scott" => PhaseKind::NeymanScott {
            rate,
            concurrency,
            cluster_size: parameters.cluster_size.unwrap_or_else(default_cluster_size),
            cluster_span: parameters.cluster_span.unwrap_or_else(default_cluster_span),
        },
        "bartlett_lewis" => PhaseKind::BartlettLewis {
            rate,
            concurrency,
            cluster_size: parameters.cluster_size.unwrap_or_else(default_cluster_size),
            cluster_span: parameters.cluster_span.unwrap_or_else(default_cluster_span),
        },
        "cox" => PhaseKind::Cox {
            rate,
            concurrency,
            intensity_shape: parameters
                .intensity_shape
                .unwrap_or_else(default_intensity_shape),
            intensity_interval: parameters
                .intensity_interval
                .unwrap_or_else(default_intensity_interval),
        },
        _ => bail!("unsupported arrival pattern {pattern:?}"),
    })
}

pub(crate) fn default_config_phase_type() -> String {
    "concurrency".to_owned()
}

/// Lower one decoded phase item to its wire phase, applying every Config v2
/// phase check in the oracle's first-error order. `default_role` is the role
/// the item's list placement implies (`warmup:` / `profiling:`).
pub(crate) fn lower_phase_item(
    item: &PartialPhase,
    default_role: Option<PhaseRole>,
) -> Result<Phase> {
    let name = item.name.explicit().cloned();
    let kind = item.kind.explicit().cloned();
    let concurrency = item.concurrency.explicit().cloned();
    let prefill_concurrency = item.prefill_concurrency.explicit().cloned();
    let rate = item.rate.explicit().cloned();
    let users = item.users.explicit().cloned();
    let rate_series = item.rate_series.explicit().cloned();
    let smoothness = item.smoothness.explicit().cloned();
    let auto_offset = item.auto_offset.explicit().cloned();
    let start_offset = item.start_offset.explicit().cloned();
    let end_offset = item.end_offset.explicit().cloned();
    let requests = item.requests.explicit().cloned();
    let sessions = item.sessions.explicit().cloned();
    let duration = item.duration.explicit().cloned();
    let grace_period = item.grace_period.explicit().cloned();
    let concurrency_ramp = item.concurrency_ramp.explicit().cloned();
    let prefill_ramp = item.prefill_ramp.explicit().cloned();
    let rate_ramp = item.rate_ramp.explicit().cloned();
    let failed_request_threshold = item.failed_request_threshold.explicit().cloned();
    let agentic_cache_warmup_duration = item.agentic_cache_warmup_duration.explicit().cloned();
    let agentic_warmup_grace_period = item.agentic_warmup_grace_period.explicit().cloned();
    let seamless = item.seamless.explicit().cloned();
    let timing_mode = item.timing_mode.explicit().cloned();
    let warmup_requests_per_lane = item.warmup_requests_per_lane.explicit().cloned();
    let cancellation = item.cancellation.explicit().cloned();
    let exclude_from_results = item.exclude_from_results.explicit().cloned();
    let adaptive_scale = item.adaptive_scale.explicit().cloned();
    let phase_type = item
        .phase_type
        .explicit()
        .cloned()
        .unwrap_or_else(default_config_phase_type);
    let sla = item.sla.explicit().cloned().unwrap_or_default();
    let name = name.unwrap_or_else(|| match default_role {
        Some(PhaseRole::Warmup) => "warmup".to_owned(),
        _ => "profiling".to_owned(),
    });
    let role = infer_phase_role(&name, kind.or(default_role));
    // Oracle parity: the canonical names
    // `warmup` and `profiling` are reserved for phases of that kind,
    // checked against the resolved role — an explicit `kind`, or the role
    // implied by the `warmup:`/`profiling:` list placement, that
    // disagrees with a reserved name fails closed. The name match is
    // exact and case-sensitive (Python `in` on a str set).
    if let Some(reserved) = reserved_phase_role(&name) {
        ensure!(
            role == Some(reserved),
            "Phase name '{name}' is reserved for kind '{reserved}'; got kind '{}'.",
            // A reserved name always resolves a role (inference maps it),
            // so the failure branch always prints the authored kind.
            role.map_or_else(|| "none".to_owned(), |role| role.to_string())
        );
    }
    // Oracle parity: an authored excludeFromResults
    // must agree with the phase kind — warmup is always excluded and
    // profiling always included. A kindless phase (a non-canonical name
    // with no kind, which the oracle rejects but native accepts) keeps
    // its authored value.
    if let (Some(role), Some(authored)) = (role, exclude_from_results) {
        let required = matches!(role, PhaseRole::Warmup);
        ensure!(
            authored == required,
            "phase {name:?}: excludeFromResults must be {required} for kind '{role}' \
             (warmup is always excluded; profiling is always included)"
        );
    }
    let mut phase = default_phase();
    phase.common.name = name;
    phase.common.kind = role;
    phase.common.exclude_from_results =
        exclude_from_results.unwrap_or(matches!(role, Some(PhaseRole::Warmup)));
    phase.common.seamless = seamless.unwrap_or(false);
    phase.common.requests = requests;
    phase.common.sessions = sessions;
    phase.common.prefill_concurrency = prefill_concurrency;
    phase.common.duration = duration
        .map(|duration| duration.to_positive_seconds("duration"))
        .transpose()?;
    phase.common.grace_period = grace_period
        .map(|grace_period| grace_period.to_non_negative_seconds("gracePeriod"))
        .transpose()?;
    // Oracle parity: a grace period is a drain window
    // on a duration-bounded phase, so it requires duration to be set.
    ensure!(
        phase.common.grace_period.is_none() || phase.common.duration.is_some(),
        "phase {:?}: gracePeriod requires duration to be set",
        phase.common.name
    );
    phase.common.concurrency_ramp = concurrency_ramp
        .map(|ramp| ramp.into_ramp("concurrencyRamp"))
        .transpose()?;
    phase.common.prefill_ramp = prefill_ramp
        .map(|ramp| ramp.into_ramp("prefillRamp"))
        .transpose()?;
    phase.common.rate_ramp = rate_ramp
        .map(|ramp| ramp.into_ramp("rateRamp"))
        .transpose()?;
    // Same fail-closed rule as the CLI flags: a non-finite value would
    // serialize as null on the protocol-v2 wire, silently discarding the
    // authored value; the oracle's Field bounds
    // cover the rest.
    ensure!(
        failed_request_threshold.is_none_or(|value| value.is_finite()),
        "failedRequestThreshold must be finite"
    );
    ensure!(
        failed_request_threshold.is_none_or(|value| (0.0..=1.0).contains(&value)),
        "failedRequestThreshold must be between 0 and 1"
    );
    phase.common.failed_request_threshold = failed_request_threshold;
    ensure!(
        agentic_cache_warmup_duration.is_none_or(|value| value.is_finite()),
        "agenticCacheWarmupDuration must be finite; native runs do not support infinite \
         durations, use a large finite value"
    );
    ensure!(
        agentic_cache_warmup_duration.is_none_or(|value| value > 0.0),
        "agenticCacheWarmupDuration must be greater than 0"
    );
    phase.common.agentic_cache_warmup_duration = agentic_cache_warmup_duration;
    ensure!(
        agentic_warmup_grace_period.is_none_or(|value| value.is_finite()),
        "agenticWarmupGracePeriod must be finite; native runs do not support infinite \
         durations, use a large finite value"
    );
    ensure!(
        agentic_warmup_grace_period.is_none_or(|value| value >= 0.0),
        "agenticWarmupGracePeriod must be non-negative"
    );
    phase.common.agentic_warmup_grace_period = agentic_warmup_grace_period;
    phase.common.timing_mode = timing_mode;
    phase.common.warmup_requests_per_lane = warmup_requests_per_lane;
    phase.common.cancellation = cancellation;
    phase.common.adaptive_scale = adaptive_scale
        .filter(|adaptive| adaptive.enabled)
        .map(|adaptive| adaptive.into_value(concurrency, sla))
        .transpose()?;
    // Oracle parity (RatePhaseConfig): rate is
    // Field(gt=0); non-finite rejects for the same wire reason above.
    ensure!(
        rate.is_none_or(|value| value.is_finite()),
        "rate must be finite; native runs do not support infinite rates, use a large \
         finite value"
    );
    ensure!(
        rate.is_none_or(|value| value > 0.0),
        "rate must be greater than 0"
    );
    // Python RatePhaseConfig checks mutual exclusion before the
    // UserCentricPhase series restriction. Check authored fields before
    // loading the series file, and leave the series-only user-centric case
    // to the shared config validator for its Python error text.
    if rate.is_some() && rate_series.is_some() {
        if phase_type == "user_centric" {
            bail!("rate and rate_series are mutually exclusive");
        }
        bail!("rate and rateSeries are mutually exclusive");
    }
    ensure!(
        rate_series.is_none()
            || matches!(
                phase_type.as_str(),
                "poisson"
                    | "gamma"
                    | "constant"
                    | "neyman_scott"
                    | "bartlett_lewis"
                    | "cox"
                    | "user_centric"
            ),
        "rateSeries requires a rate-controlled phase type (poisson, gamma, or constant)"
    );
    let rate_series = rate_series
        .as_ref()
        .map(resolve_config_rate_series)
        .transpose()?;
    phase.common.rate_series = rate_series.clone();
    ensure!(
        phase_type != "user_centric" || smoothness.is_none(),
        "phase {:?}: smoothness is not supported on user_centric phases",
        phase.common.name
    );
    ensure!(
        phase_type != "fixed_schedule" || rate.is_none(),
        "phase {:?}: rate is not supported on fixed_schedule phases",
        phase.common.name
    );
    // The oracle's strict phase models reject fields that do
    // not apply to the authored type with `extra_forbidden`
    // (BasePhaseConfig extra="forbid"); the flat
    // authoring must refuse them instead of silently discarding them in
    // variant construction. `rateSeries` is owned by the check above
    // (its message is pinned).
    ArrivalParameters::from_item(item).validate(&phase_type)?;
    let inapplicable: &[(&str, bool)] = match phase_type.as_str() {
        "concurrency" => &[
            ("rate", rate.is_some()),
            ("smoothness", smoothness.is_some()),
            ("users", users.is_some()),
            ("autoOffset", auto_offset.is_some()),
            ("startOffset", start_offset.is_some()),
            ("endOffset", end_offset.is_some()),
        ],
        "poisson" | "constant" | "neyman_scott" | "bartlett_lewis" | "cox" => &[
            ("smoothness", smoothness.is_some()),
            ("users", users.is_some()),
            ("autoOffset", auto_offset.is_some()),
            ("startOffset", start_offset.is_some()),
            ("endOffset", end_offset.is_some()),
        ],
        "gamma" => &[
            ("users", users.is_some()),
            ("autoOffset", auto_offset.is_some()),
            ("startOffset", start_offset.is_some()),
            ("endOffset", end_offset.is_some()),
        ],
        "user_centric" => &[
            ("autoOffset", auto_offset.is_some()),
            ("startOffset", start_offset.is_some()),
            ("endOffset", end_offset.is_some()),
        ],
        "fixed_schedule" => &[
            ("smoothness", smoothness.is_some()),
            ("users", users.is_some()),
        ],
        // `source_paced` carries the common block, its `type` tag and an
        // optional stream-count `concurrency`; the graph source owns the pace,
        // so an authored rate or offset has nothing to bind.
        "source_paced" => &[
            ("rate", rate.is_some()),
            ("smoothness", smoothness.is_some()),
            ("users", users.is_some()),
            ("autoOffset", auto_offset.is_some()),
            ("startOffset", start_offset.is_some()),
            ("endOffset", end_offset.is_some()),
        ],
        _ => &[],
    };
    if let Some((field, _)) = inapplicable.iter().find(|(_, authored)| *authored) {
        bail!(
            "phase {:?}: {field} is not supported on {} phases",
            phase.common.name,
            phase_type
        );
    }
    // Validate authored gamma shape before CLI overlays can replace the
    // phase kind, matching the oracle's pre-override model validation.
    ensure!(
        phase_type != "gamma" || smoothness.is_none_or(|value| value.is_finite() && value > 0.0),
        "Phase '{}': smoothness must be finite and greater than 0",
        phase.common.name
    );
    phase.kind = match phase_type.as_str() {
        "concurrency" => PhaseKind::Concurrency {
            concurrency: concurrency.unwrap_or(1),
        },
        "poisson" => PhaseKind::Poisson {
            rate: rate
                .or_else(|| rate_series.as_ref().map(RateSeries::initial_qps))
                .context("poisson phase requires rate or rateSeries")?,
            concurrency,
        },
        "gamma" => PhaseKind::Gamma {
            rate: rate
                .or_else(|| rate_series.as_ref().map(RateSeries::initial_qps))
                .context("gamma phase requires rate or rateSeries")?,
            concurrency,
            smoothness,
        },
        "constant" => PhaseKind::Constant {
            rate: rate
                .or_else(|| rate_series.as_ref().map(RateSeries::initial_qps))
                .context("constant phase requires rate or rateSeries")?,
            concurrency,
        },
        "neyman_scott" | "bartlett_lewis" | "cox" => arrival_kind(
            &phase_type,
            rate.or_else(|| rate_series.as_ref().map(RateSeries::initial_qps))
                .with_context(|| format!("{phase_type} phase requires rate or rateSeries"))?,
            concurrency,
            None,
            ArrivalParameters::from_item(item),
        )?,
        "fixed_schedule" => {
            // Oracle parity (FixedSchedulePhase): the
            // offsets are non-negative, autoOffset (default true) cannot
            // combine with an explicit startOffset, and the window must
            // be ordered. An optional concurrency caps concurrently open
            // conversations, as `FixedSchedulePhase.concurrency` does.
            let auto_offset = auto_offset.unwrap_or(true);
            ensure!(
                !(auto_offset && start_offset.is_some()),
                "phase {:?}: autoOffset cannot be true when startOffset is set",
                phase.common.name
            );
            for (field, offset) in [("startOffset", start_offset), ("endOffset", end_offset)] {
                ensure!(
                    offset.is_none_or(|offset| offset >= 0),
                    "phase {:?}: {field} must be >= 0",
                    phase.common.name
                );
            }
            ensure!(
                start_offset
                    .zip(end_offset)
                    .is_none_or(|(start, end)| start <= end),
                "phase {:?}: startOffset must be <= endOffset",
                phase.common.name
            );
            PhaseKind::FixedSchedule {
                auto_offset,
                start_offset,
                end_offset,
                concurrency,
            }
        }
        "user_centric" => PhaseKind::UserCentric {
            // Python validates the rate source before the user-centric
            // constraint: both set is "mutually exclusive"; a series alone
            // reaches config validation, which rejects it by name.
            rate: match (rate, rate_series.as_ref()) {
                (Some(_), Some(_)) => bail!("rate and rate_series are mutually exclusive"),
                (Some(rate), None) => rate,
                (None, Some(series)) => series.initial_qps(),
                (None, None) => bail!("rate-controlled phases require rate or rate_series"),
            },
            users: users.context("user_centric phase requires users")?,
            concurrency,
        },
        // The graph source sets the pace; the kind carries no rate (spec
        // "Load models"). An authored concurrency overrides a streams
        // profile's `concurrent_sessions`.
        "source_paced" => PhaseKind::SourcePaced { concurrency },
        other => bail!("unsupported Config-v2 phase type {other:?}"),
    };
    Ok(phase)
}

#[cfg(any(test, feature = "test-util"))]
impl CanonicalPhaseYaml {
    /// Decode and lower one phase item, as a `phases:` entry (`None`) or a
    /// `warmup:`/`profiling:` entry.
    pub fn into_phase(self, default_role: Option<PhaseRole>) -> Result<Phase> {
        let mut item = PartialPhase::default();
        self.apply(&mut item)?;
        lower_phase_item(&item, default_role)
    }
}

/// Lower the document's phase items into wire phases at materialization:
/// each item with its placement role, the first-phase `seamless` refusal,
/// and the document scenario's timing defaults.
pub fn lower_phase_items(
    items: &[(PartialPhase, Option<PhaseRole>)],
    scenario: Option<&str>,
) -> Result<Vec<Phase>> {
    let mut phases = items
        .iter()
        .map(|(item, placement)| lower_phase_item(item, *placement))
        .collect::<Result<Vec<_>>>()?;
    // Oracle parity (validate_seamless_not_on_first_phase):
    // seamless enters a phase from its predecessor, so the first phase can
    // never author it.
    if let Some(first) = phases.first() {
        ensure!(
            !first.common.seamless,
            "phase {:?} cannot author seamless on the first phase; seamless transitions \
             only apply to subsequent phases",
            first.common.name
        );
    }
    crate::resolve::options::config::values::apply_scenario_timing_mode(&mut phases, scenario);
    Ok(phases)
}

/// Decode the authored phase lists into per-field items, each with the role
/// its list placement implies: `phases:` items carry none, and the
/// `warmup:`/`profiling:` sections (mutually exclusive with `phases:`) list
/// warmup items before profiling items.
pub fn decode_phase_items(
    phases: Option<OneOrMany<CanonicalPhaseYaml>>,
    warmup: Option<OneOrMany<CanonicalPhaseYaml>>,
    profiling: Option<OneOrMany<CanonicalPhaseYaml>>,
) -> Result<Vec<(PartialPhase, Option<PhaseRole>)>> {
    let placed = [
        (phases, None),
        (warmup, Some(PhaseRole::Warmup)),
        (profiling, Some(PhaseRole::Profiling)),
    ];
    let mut items = Vec::new();
    for (list, placement) in placed {
        for authored in list.map(OneOrMany::into_vec).unwrap_or_default() {
            let mut item = PartialPhase::default();
            authored.apply(&mut item)?;
            items.push((item, placement));
        }
    }
    Ok(items)
}

/// Agentic-replay knobs the oracle authors per phase
/// (`trajectoryStartMinRatio`/`trajectoryStartMaxRatio`/`burstPhaseStarts`/
/// `systemIdleGapCapSeconds`). Native deliberately carries them once at run
/// level (`BenchmarkConfig`); the per-phase placement retired with the
/// Python phase model, so Config-v2
/// accepts the oracle's per-phase spellings and hoists them: every phase
/// that authors a knob must agree on the value, and the hoisted value must
/// agree with the `benchmark.*` key. Disagreement is rejected rather than
/// silently picking a winner. The fold is the declared absence
/// policy of the run-level knob options (`grouped(PhaseAgenticKnobs::derive_run_knobs)`
/// in the scalar owner's grammar; the list items' knob fields spell it
/// `derived(...)`): it validates at the decode position and derives the
/// run-level values where the phase items lower ([`derive_run_knobs`]).
#[derive(Default)]
pub struct PhaseAgenticKnobs {
    pub trajectory_start_min_ratio: Option<f64>,
    pub trajectory_start_max_ratio: Option<f64>,
    pub burst_phase_starts: Option<bool>,
    pub finite_replay: Option<bool>,
    pub(crate) system_idle_gap_cap_seconds: Option<f64>,
}

impl PhaseAgenticKnobs {
    pub fn collect<'a>(phases: impl IntoIterator<Item = &'a PartialPhase>) -> Result<Self> {
        let mut knobs = Self::default();
        for phase in phases {
            if let Some(&seconds) = phase.system_idle_gap_cap_seconds.explicit() {
                ensure!(
                    seconds.is_finite() && seconds >= 0.0,
                    "phase {:?}: systemIdleGapCapSeconds must be finite and non-negative",
                    phase_label(phase)
                );
            }
            fold_phase_knob(
                &mut knobs.trajectory_start_min_ratio,
                "trajectoryStartMinRatio",
                phase,
                phase.trajectory_start_min_ratio.explicit().copied(),
            )?;
            fold_phase_knob(
                &mut knobs.trajectory_start_max_ratio,
                "trajectoryStartMaxRatio",
                phase,
                phase.trajectory_start_max_ratio.explicit().copied(),
            )?;
            fold_phase_knob(
                &mut knobs.burst_phase_starts,
                "burstPhaseStarts",
                phase,
                phase.burst_phase_starts.explicit().copied(),
            )?;
            fold_phase_knob(
                &mut knobs.finite_replay,
                "finiteReplay",
                phase,
                phase.finite_replay.explicit().copied(),
            )?;
            fold_phase_knob(
                &mut knobs.system_idle_gap_cap_seconds,
                "systemIdleGapCapSeconds",
                phase,
                phase.system_idle_gap_cap_seconds.explicit().copied(),
            )?;
        }
        Ok(knobs)
    }

    /// The declared run-level derivation (the benchmark knob options'
    /// absence policy, `grouped(PhaseAgenticKnobs::derive_run_knobs)` in the scalar
    /// grammar), evaluated where the
    /// phase items lower: each hoisted knob fills the run-level slot only
    /// when the document's root key and the dataset's `synthesis` spelling
    /// left it absent. The three-spelling conflict policy and the window
    /// validation fired at decode; this fold only derives what decode
    /// already validated. The store matches the generated operation's (the
    /// benchmark owner's `RootNode` leaves store through the `cli` slot;
    /// a CLI flag's own operation applies in the higher CLI layer and
    /// wins).
    pub(crate) fn derive_run_knobs(
        &self,
        config: &mut crate::resolve::options::canonical_plan::PartialConfig,
    ) {
        fn fill<T: Copy>(
            slot: &mut crate::resolve::options::canonical_plan::RootNode<T>,
            value: Option<T>,
        ) {
            if slot.cli.is_none() {
                slot.cli = value;
            }
        }
        fill(
            &mut config.trajectory_start_min_ratio,
            self.trajectory_start_min_ratio,
        );
        fill(
            &mut config.trajectory_start_max_ratio,
            self.trajectory_start_max_ratio,
        );
        fill(&mut config.burst_phase_starts, self.burst_phase_starts);
        fill(&mut config.finite_replay, self.finite_replay);
        fill(
            &mut config.system_idle_gap_cap_seconds,
            self.system_idle_gap_cap_seconds,
        );
    }
}

/// Name a phase in an authoring error before `lower_phase_item` has assigned the
/// role-derived default name.
pub(crate) fn phase_label(phase: &PartialPhase) -> &str {
    phase.name.explicit().map_or("<unnamed>", String::as_str)
}

/// Fold one phase's authoring of a run-level knob: the first authored value
/// wins the slot and every later phase must agree with it.
pub(crate) fn fold_phase_knob<T>(
    slot: &mut Option<T>,
    field: &str,
    phase: &PartialPhase,
    value: Option<T>,
) -> Result<()>
where
    T: Copy + PartialEq + std::fmt::Display,
{
    let Some(value) = value else {
        return Ok(());
    };
    match *slot {
        Some(first) => ensure!(
            first == value,
            "phase {:?}: {field} ({value}) disagrees with an earlier phase's {first}; \
             native carries {field} once at run level — author it as benchmark.{field} \
             or use one agreed phase value",
            phase_label(phase)
        ),
        None => *slot = Some(value),
    }
    Ok(())
}

/// Merge a hoisted phase-level knob with its `benchmark.*` key: agreement
/// collapses to one value, disagreement is an authoring error.
pub fn merge_phase_knob<T>(
    field: &str,
    benchmark: Option<T>,
    hoisted: Option<T>,
) -> Result<Option<T>>
where
    T: Copy + PartialEq + std::fmt::Display,
{
    match (benchmark, hoisted) {
        (Some(benchmark), Some(hoisted)) => {
            ensure!(
                benchmark == hoisted,
                "phase-level {field} ({hoisted}) conflicts with benchmark.{field} ({benchmark}); \
                 author it once"
            );
            Ok(Some(benchmark))
        }
        (benchmark, hoisted) => Ok(benchmark.or(hoisted)),
    }
}

/// Resolve a field that Config-v2 accepts under both a flat spelling
/// (`adaptive_scale.min_concurrency`) and the nested `control.min` block.
/// Matches the upstream Python lowering order
/// (`aiperf.config.adaptive_scale_phase.lower_adaptive_scale_details`),
/// which copies the flat fields first and then overwrites them from
/// `control`: the nested block silently wins when both are authored.
pub(crate) fn resolve_config_control_field<T>(flat: Option<T>, control: Option<T>) -> Option<T> {
    control.or(flat)
}

impl ConfigAdaptiveScale {
    pub(crate) fn into_value(
        self,
        authored_concurrency: Option<u32>,
        sla: BTreeMap<String, BTreeMap<String, ConfigSlaThreshold>>,
    ) -> Result<AdaptiveScale> {
        let control = self.control;
        let control_variable = resolve_config_control_field(
            self.control_variable,
            control
                .as_ref()
                .and_then(|control| control.variable.clone()),
        )
        .context("adaptive_scale requires control_variable (or control.variable)")?;
        let min_concurrency = resolve_config_control_field(
            self.min_concurrency,
            control.as_ref().and_then(|control| control.min),
        );
        let maximum = resolve_config_control_field(
            self.maximum,
            control.as_ref().and_then(|control| control.max),
        );
        let minimum = min_concurrency.unwrap_or(1);
        let maximum = maximum.unwrap_or_else(|| {
            let concurrency = u64::from(authored_concurrency.unwrap_or(1));
            if control_variable == "prefill_concurrency" {
                // The controller cannot grow prefill admission above the
                // session cap. Its optional maximum must be usable by default.
                concurrency
            } else {
                concurrency.max(minimum).saturating_mul(8)
            }
        });
        // Semantic bounds are checked by config validation after required
        // fields, phase applicability, and ramp conflicts, in oracle order.
        let mut sla_filters = Vec::new();
        for (metric_tag, stats) in sla {
            for (stat, threshold) in stats {
                match (threshold.le, threshold.ge) {
                    (Some(value), None) => sla_filters.push(SlaFilter {
                        metric_tag: metric_tag.clone(),
                        stat,
                        op: "le".to_owned(),
                        threshold: value,
                    }),
                    (None, Some(value)) => sla_filters.push(SlaFilter {
                        metric_tag: metric_tag.clone(),
                        stat,
                        op: "ge".to_owned(),
                        threshold: value,
                    }),
                    _ => bail!(
                        "adaptive_scale SLA {metric_tag} must specify exactly one of le or ge"
                    ),
                }
            }
        }
        // Config-v2 may author several SLA filters. The native adaptive
        // controller records one boundary diagnostic, so latency is the
        // product primary whenever supplied; remaining filters retain stable
        // lexical order from the typed map.
        sla_filters.sort_by_key(|filter| {
            (
                !filter.metric_tag.contains("latency"),
                filter.metric_tag.clone(),
                filter.stat.clone(),
            )
        });
        Ok(AdaptiveScale {
            control_variable,
            minimum: serde_json::Number::from(minimum),
            maximum: serde_json::Number::from(maximum),
            assessment_period_seconds: self.assessment_period,
            sustain_duration_seconds: self.sustain_duration,
            min_completed_requests: self.min_completed_requests,
            strategy_type: self.strategy.strategy_type,
            step_policy: self.strategy.step_policy,
            base_step: self.strategy.base_step,
            max_step_multiplier: self.strategy.max_step_multiplier,
            step_percent: self.strategy.step_percent,
            sla_filters,
        })
    }
}

/// The CLI layer of the phase owner: every declared phase CLI surface's field
/// operation folded into one per-field item per selector, plus the generator
/// evidence the CLI lowering policies read. [`lower_cli_phases`] reads it
/// through accessors named after the authored flags.
#[derive(Clone, Debug, Default)]
pub(crate) struct PhaseCliLayer {
    /// Operations selecting `phases[@profiling]`.
    pub(crate) profiling: PartialPhase,
    /// Operations selecting `phases[@warmup]`.
    pub(crate) warmup: PartialPhase,
    /// Compile-time evidence; `None` when no CLI phase layer was compiled
    /// (the run then lowers the declared default list unchanged).
    pub(crate) context: Option<PhaseCliContext>,
}

/// Evidence the CLI phase lowering needs beyond the authored fields.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhaseCliContext {
    /// `--concurrency` authored more than one (swept) value; a CLI-created
    /// warmup then inherits concurrency 1 instead of the profiling value.
    pub swept_concurrency: bool,
    /// The CLI `--scenario`, whose timing mode CLI-built phases carry.
    pub scenario: Option<String>,
    /// A profiling rate synthesized from an adaptive `rate` dimension rather
    /// than an authored CLI rate. Warmup must not inherit this seed.
    pub adaptive_rate_seeded: bool,
    /// The run's dataset is the `generated_agent` graph source, whose profile
    /// `[load]` section owns the arrival pace. When the user authors no phase
    /// kind, rate or rate series, the CLI-only lowering writes a
    /// `source_paced` profiling phase instead of the `concurrency` default.
    pub source_paced_dataset: bool,
}

/// The bare seconds a CLI surface packs. The phase CLI layer folds only
/// CLI-authored values, which pack as `Seconds`; a Config-v2 literal rides
/// the YAML layer and never reaches this fold.
fn seconds(duration: &ConfigDuration) -> Result<f64> {
    match duration {
        ConfigDuration::Seconds(seconds) => Ok(*seconds),
        ConfigDuration::Literal(literal) => Err(anyhow!(
            "the CLI phase layer packs bare-second durations; got literal {literal:?}"
        )),
    }
}

/// The bare seconds a CLI ramp surface packs; see [`seconds`].
fn ramp_seconds(ramp: &ConfigRamp) -> Result<f64> {
    match ramp {
        ConfigRamp::Number(seconds) => Ok(*seconds),
        ConfigRamp::Literal(_) | ConfigRamp::Detailed(_) => Err(anyhow!(
            "the CLI phase layer packs bare-second ramps; got {ramp:?}"
        )),
    }
}

impl PhaseCliLayer {
    pub(crate) fn request_count(&self) -> Option<u64> {
        self.profiling.requests.explicit().copied()
    }
    pub fn concurrency(&self) -> Option<u32> {
        self.profiling.concurrency.explicit().copied()
    }
    /// `--concurrency` when it authored exactly one value.
    fn single_concurrency(&self) -> Option<u32> {
        self.concurrency().filter(|_| {
            !self
                .context
                .as_ref()
                .is_some_and(|context| context.swept_concurrency)
        })
    }
    pub(crate) fn prefill_concurrency(&self) -> Option<u32> {
        self.profiling.prefill_concurrency.explicit().copied()
    }
    pub(crate) fn num_conversations(&self) -> Option<PhaseSessions> {
        self.profiling.sessions.explicit().copied()
    }
    pub(crate) fn benchmark_duration(&self) -> Result<Option<f64>> {
        self.profiling.duration.explicit().map(seconds).transpose()
    }
    pub(crate) fn benchmark_grace_period(&self) -> Result<Option<f64>> {
        self.profiling
            .grace_period
            .explicit()
            .map(seconds)
            .transpose()
    }
    pub(crate) fn request_rate(&self) -> Option<f64> {
        self.profiling.rate.explicit().copied()
    }
    pub(crate) fn request_rate_series(&self) -> Option<&ConfigRateSeries> {
        self.profiling.rate_series.explicit()
    }
    pub(crate) fn arrival_pattern(&self) -> Option<&str> {
        self.profiling
            .arrival_pattern
            .explicit()
            .map(String::as_str)
    }
    pub(crate) fn arrival_smoothness(&self) -> Option<f64> {
        self.profiling.smoothness.explicit().copied()
    }
    pub(crate) fn user_centric_rate(&self) -> Option<f64> {
        self.profiling.user_centric_rate.explicit().copied()
    }
    pub(crate) fn num_users(&self) -> Option<u32> {
        self.profiling.users.explicit().copied()
    }
    pub(crate) fn concurrency_ramp_duration(&self) -> Result<Option<f64>> {
        self.profiling
            .concurrency_ramp
            .explicit()
            .map(ramp_seconds)
            .transpose()
    }
    pub(crate) fn prefill_concurrency_ramp_duration(&self) -> Result<Option<f64>> {
        self.profiling
            .prefill_ramp
            .explicit()
            .map(ramp_seconds)
            .transpose()
    }
    pub(crate) fn request_rate_ramp_duration(&self) -> Result<Option<f64>> {
        self.profiling
            .rate_ramp
            .explicit()
            .map(ramp_seconds)
            .transpose()
    }
    pub(crate) fn failed_request_threshold(&self) -> Option<f64> {
        self.profiling.failed_request_threshold.explicit().copied()
    }
    pub(crate) fn agentic_cache_warmup_duration(&self) -> Option<f64> {
        self.profiling
            .agentic_cache_warmup_duration
            .explicit()
            .copied()
    }
    pub(crate) fn warmup_requests_per_lane(&self) -> Option<u32> {
        self.profiling.warmup_requests_per_lane.explicit().copied()
    }
    pub(crate) fn agentic_warmup_grace_period(&self) -> Option<f64> {
        self.profiling
            .agentic_warmup_grace_period
            .explicit()
            .copied()
    }
    pub(crate) fn request_cancellation_rate(&self) -> Option<f64> {
        self.profiling.cancellation_rate.explicit().copied()
    }
    pub(crate) fn request_cancellation_delay(&self) -> Option<f64> {
        self.profiling.cancellation_delay.explicit().copied()
    }
    pub(crate) fn fixed_schedule(&self) -> bool {
        self.profiling.fixed_schedule.explicit() == Some(&true)
    }
    /// Whether the run's dataset is the `generated_agent` graph source (the
    /// source-paced lowering's dataset evidence).
    fn source_paced_dataset(&self) -> bool {
        self.context
            .as_ref()
            .is_some_and(|context| context.source_paced_dataset)
    }
    /// Whether the CLI-only lowering selects the `source_paced` kind: the
    /// dataset is a source-paced graph source and no authored value chooses
    /// another kind. An authored `--concurrency` does not choose another kind:
    /// it is the `source_paced` phase's stream-count override, so it stays on
    /// the item and reaches `PhaseKind::SourcePaced { concurrency }`. The
    /// authored values are read before any default is applied, so this is the
    /// same decision the kind arm in [`cli_profiling_item`] makes — one owner,
    /// two readers.
    fn selects_source_paced(&self) -> bool {
        !self.fixed_schedule()
            && self.user_centric_rate().is_none()
            && self.request_rate().is_none()
            && self.request_rate_series().is_none()
            && self.source_paced_dataset()
            && self.arrival_pattern().is_none()
    }
    pub(crate) fn no_fixed_schedule(&self) -> bool {
        self.profiling.fixed_schedule.explicit() == Some(&false)
    }
    pub(crate) fn fixed_schedule_auto_offset(&self) -> Option<bool> {
        self.profiling.auto_offset.explicit().copied()
    }
    pub(crate) fn fixed_schedule_start_offset(&self) -> Option<i64> {
        self.profiling.start_offset.explicit().copied()
    }
    pub(crate) fn warmup_request_count(&self) -> Option<u64> {
        self.warmup.requests.explicit().copied()
    }
    pub(crate) fn warmup_duration(&self) -> Result<Option<f64>> {
        self.warmup.duration.explicit().map(seconds).transpose()
    }
    pub(crate) fn num_warmup_sessions(&self) -> Option<PhaseSessions> {
        self.warmup.sessions.explicit().copied()
    }
    pub(crate) fn warmup_concurrency(&self) -> Option<u32> {
        self.warmup.concurrency.explicit().copied()
    }
    pub(crate) fn warmup_prefill_concurrency(&self) -> Option<u32> {
        self.warmup.prefill_concurrency.explicit().copied()
    }
    pub(crate) fn warmup_request_rate(&self) -> Option<f64> {
        self.warmup.rate.explicit().copied()
    }
    pub(crate) fn warmup_arrival_pattern(&self) -> Option<&str> {
        self.warmup.arrival_pattern.explicit().map(String::as_str)
    }
    pub(crate) fn warmup_grace_period(&self) -> Result<Option<f64>> {
        self.warmup.grace_period.explicit().map(seconds).transpose()
    }
    pub(crate) fn warmup_concurrency_ramp_duration(&self) -> Result<Option<f64>> {
        self.warmup
            .concurrency_ramp
            .explicit()
            .map(ramp_seconds)
            .transpose()
    }
    pub(crate) fn warmup_prefill_concurrency_ramp_duration(&self) -> Result<Option<f64>> {
        self.warmup
            .prefill_ramp
            .explicit()
            .map(ramp_seconds)
            .transpose()
    }
    pub(crate) fn warmup_request_rate_ramp_duration(&self) -> Result<Option<f64>> {
        self.warmup
            .rate_ramp
            .explicit()
            .map(ramp_seconds)
            .transpose()
    }
    fn has_warmup_trigger(&self) -> Result<bool> {
        Ok(self.warmup_request_count().is_some()
            || self.warmup_duration()?.is_some()
            || self.num_warmup_sessions().is_some())
    }
}

/// Whether the CLI layer lowers onto an authored phase list (`--config`) or
/// builds the list itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PhaseLayerBase {
    Config,
    CliOnly,
}

/// Lower the CLI phase layer: the declared defaulting and kind-assembly
/// policy of the phase owner's CLI surfaces. Against an authored list
/// (`config_authored`) the layer becomes field overlays on the selected items
/// plus, without an authored warmup, a CLI-created warmup item; without one
/// it builds the profiling item (and its warmup) from the default list. The
/// provenance of every authored CLI field is captured either way.
///
/// Returns the field overlays to apply before every later operation.
pub(crate) fn lower_cli_phases(
    phases: &mut Vec<Phase>,
    config_authored: bool,
    cli: &PhaseCliLayer,
    provenance: Option<&mut std::collections::BTreeSet<String>>,
) -> Result<Vec<SelectedPhaseOverlay>> {
    let Some(context) = &cli.context else {
        return Ok(Vec::new());
    };
    let config_profiling_phase = config_authored
        .then(|| {
            phases
                .iter()
                .find(|phase| phase.common.kind == Some(PhaseRole::Profiling))
                .cloned()
        })
        .flatten();
    let configured_concurrency = config_profiling_phase.as_ref().and_then(phase_concurrency);
    let config_has_warmup = config_authored
        && phases
            .iter()
            .any(|phase| phase.common.kind == Some(PhaseRole::Warmup));
    let request_count = cli.request_count().unwrap_or(10);
    let concurrency = cli
        .concurrency()
        .unwrap_or(configured_concurrency.unwrap_or(1));
    let rate_concurrency = cli
        .concurrency()
        .or(config_authored.then_some(configured_concurrency).flatten());
    let base = if config_authored {
        PhaseLayerBase::Config
    } else {
        PhaseLayerBase::CliOnly
    };
    let mut selected = Vec::new();
    let mut prepended_warmup = None;
    cli_phase_overlays(
        &mut selected,
        &mut prepended_warmup,
        cli,
        request_count,
        concurrency,
        rate_concurrency,
        config_has_warmup,
        config_profiling_phase.as_ref(),
        base,
    )?;
    if let Some(fields) = provenance {
        capture_cli_phase_fields(fields, cli, &selected, prepended_warmup.as_ref(), base);
    }
    if base == PhaseLayerBase::CliOnly {
        // The CLI layer authors the whole list as per-field partial items
        // (the warmup when a stop bound is authored, then the profiling
        // item); the shared lowering builds the wire items.
        let mut items = Vec::new();
        if cli.has_warmup_trigger()? {
            items.push((
                cli_warmup_partial(cli, concurrency)?,
                Some(PhaseRole::Warmup),
            ));
        }
        items.push((
            cli_profiling_item(cli, request_count, rate_concurrency)?,
            Some(PhaseRole::Profiling),
        ));
        *phases = lower_phase_items(&items, context.scenario.as_deref())?;
        return Ok(Vec::new());
    }
    if let Some(warmup) = prepended_warmup {
        phases.insert(0, warmup);
    }
    Ok(selected)
}

/// The CLI layer as overlays on an authored list: field edits on the
/// selected items, kind replacement for the kind-selecting flags, and a
/// CLI-created warmup when the list authors none.
#[expect(clippy::too_many_arguments)]
fn cli_phase_overlays(
    selected: &mut Vec<SelectedPhaseOverlay>,
    prepended_warmup: &mut Option<Phase>,
    cli: &PhaseCliLayer,
    request_count: u64,
    concurrency: u32,
    rate_concurrency: Option<u32>,
    config_has_warmup: bool,
    config_profiling_phase: Option<&Phase>,
    base: PhaseLayerBase,
) -> Result<()> {
    ensure!(
        base == PhaseLayerBase::CliOnly || !cli.no_fixed_schedule(),
        "These CLI flags cannot be combined with --config and would otherwise be ignored: --no-fixed-schedule. Set the equivalent values in the YAML config file, or drop --config and pass the run entirely on the command line."
    );
    let config_profiling_kind = config_profiling_phase.map(|phase| &phase.kind);
    let config_has_rate_series =
        config_profiling_phase.is_some_and(|phase| phase.common.rate_series.is_some());
    let profile = |overlay| SelectedPhaseOverlay {
        selector: PhaseSelector::Role(PhaseRole::Profiling),
        overlay,
    };
    // Oracle parity: against a
    // config-file `user_centric` phase, `--arrival-pattern` and
    // `--arrival-smoothness` are edits to a phase that already owns a `rate`
    // field — honoring them would silently drop `users` and swap the
    // closed-loop user model the config asked for, so the oracle raises
    // `ConfigurationError` ahead of any transition. The oracle's kind
    // dispatch short-circuits before the
    // arrival-pattern guard when `--fixed-schedule`, `--user-centric-rate`,
    // or `--request-rate-series` selects the kind, so those combinations keep
    // their replacement semantics; `--user-centric-rate` still resolves to a
    // `user_centric` phase, which has no `smoothness` field to overlay.
    let config_user_centric = matches!(config_profiling_kind, Some(PhaseKind::UserCentric { .. }));
    ensure!(
        cli.arrival_pattern().is_none()
            || cli.fixed_schedule()
            || cli.user_centric_rate().is_some()
            || cli.request_rate_series().is_some()
            || !config_user_centric,
        "--arrival-pattern cannot be applied to the 'user_centric' profiling phase from the config file: user-centric phases have no arrival distribution. Change the phase type in YAML to poisson/gamma/constant."
    );
    let effective_user_centric = config_profiling_kind.is_some()
        && !cli.fixed_schedule()
        && cli.request_rate_series().is_none()
        && (cli.user_centric_rate().is_some() || config_user_centric);
    ensure!(
        cli.arrival_smoothness().is_none() || !effective_user_centric,
        "--arrival-smoothness cannot be applied to the 'user_centric' profiling phase from the config file: user-centric phases have no arrival-distribution shape. Change the phase type in YAML to 'gamma' to use --arrival-smoothness."
    );
    if cli.concurrency().is_some() {
        selected.push(profile(PhaseOverlay::Concurrency(concurrency)));
    }
    if let Some(value) = cli.prefill_concurrency() {
        selected.push(profile(PhaseOverlay::PrefillConcurrency(Some(value))));
    }
    if cli.request_count().is_some() {
        selected.push(profile(PhaseOverlay::Requests(Some(request_count))));
    }
    if let Some(sessions) = cli.num_conversations() {
        selected.push(profile(PhaseOverlay::Sessions(Some(sessions))));
        if cli.request_count().is_none() {
            selected.push(profile(PhaseOverlay::Requests(None)));
        }
    }
    if let Some(rate) = cli.request_cancellation_rate() {
        selected.push(profile(PhaseOverlay::Cancellation(Some(Cancellation {
            rate,
            delay: cli.request_cancellation_delay().unwrap_or(0.0),
        }))));
    }
    if let Some(duration) = cli.concurrency_ramp_duration()? {
        selected.push(profile(PhaseOverlay::ConcurrencyRamp(Some(linear_ramp(
            duration,
        )))));
    }
    if let Some(duration) = cli.prefill_concurrency_ramp_duration()? {
        selected.push(profile(PhaseOverlay::PrefillRamp(Some(linear_ramp(
            duration,
        )))));
    }
    if let Some(duration) = cli.request_rate_ramp_duration()? {
        selected.push(profile(PhaseOverlay::RateRamp(Some(linear_ramp(duration)))));
    }
    if let Some(value) = cli.failed_request_threshold() {
        selected.push(profile(PhaseOverlay::FailedRequestThreshold(Some(value))));
    }
    if let Some(value) = cli.agentic_cache_warmup_duration() {
        selected.push(profile(PhaseOverlay::AgenticCacheWarmupDuration(Some(
            value,
        ))));
    }
    if let Some(value) = cli.warmup_requests_per_lane() {
        selected.push(profile(PhaseOverlay::WarmupRequestsPerLane(Some(value))));
    }
    if let Some(value) = cli.agentic_warmup_grace_period() {
        selected.push(profile(PhaseOverlay::AgenticWarmupGracePeriod(Some(value))));
    }
    if let Some(duration) = cli.benchmark_duration()? {
        selected.push(profile(PhaseOverlay::Duration(Some(duration))));
        selected.push(profile(PhaseOverlay::GracePeriod(Some(
            cli.benchmark_grace_period()?.unwrap_or(30.0),
        ))));
        if cli.request_count().is_none() {
            selected.push(profile(PhaseOverlay::Requests(None)));
        }
    }
    let has_config_arrival_overlay = base == PhaseLayerBase::Config
        && !cli.fixed_schedule()
        && cli.request_rate().is_none()
        && cli.request_rate_series().is_none()
        && cli.user_centric_rate().is_none();
    if let Some(pattern) = cli.arrival_pattern().filter(|_| has_config_arrival_overlay) {
        ensure!(
            matches!(
                config_profiling_kind,
                Some(
                    PhaseKind::Poisson { .. }
                        | PhaseKind::Gamma { .. }
                        | PhaseKind::NeymanScott { .. }
                        | PhaseKind::BartlettLewis { .. }
                        | PhaseKind::Cox { .. }
                        | PhaseKind::Constant { .. }
                )
            ),
            "--arrival-pattern requires a rate-controlled profiling phase"
        );
        ensure!(
            !config_has_rate_series || matches!(pattern, "neyman_scott" | "bartlett_lewis" | "cox"),
            "--arrival-pattern conflicts with the config profiling phase's rate_series: the series defines the arrival schedule. Remove --arrival-pattern or use a scalar rate instead of rate_series."
        );
        let smoothness = cli.arrival_smoothness().or(match config_profiling_kind {
            Some(PhaseKind::Gamma { smoothness, .. }) => *smoothness,
            _ => None,
        });
        selected.push(profile(PhaseOverlay::ArrivalPattern {
            pattern: if pattern == "concurrency_burst" {
                "poisson".to_owned()
            } else {
                pattern.to_owned()
            },
            smoothness,
            parameters: ArrivalParameters::from_item(&cli.profiling),
        }));
    }
    if let Some(smoothness) = cli
        .arrival_smoothness()
        .filter(|_| has_config_arrival_overlay)
    {
        ensure!(
            matches!(
                config_profiling_kind,
                Some(
                    PhaseKind::Poisson { .. }
                        | PhaseKind::Gamma { .. }
                        | PhaseKind::NeymanScott { .. }
                        | PhaseKind::BartlettLewis { .. }
                        | PhaseKind::Cox { .. }
                        | PhaseKind::Constant { .. }
                )
            ),
            "--arrival-smoothness requires a rate-controlled profiling phase"
        );
        ensure!(
            !config_has_rate_series,
            "--arrival-smoothness cannot be applied to a rate-series-only profiling phase; author gamma and smoothness in the config file or provide --request-rate-series to replace the phase explicitly"
        );
        // Bare smoothness selects gamma; argument validation permits only gamma
        // when an explicit arrival pattern accompanies smoothness.
        selected.push(profile(PhaseOverlay::ArrivalPattern {
            pattern: "gamma".to_owned(),
            smoothness: Some(smoothness),
            parameters: ArrivalParameters::from_item(&cli.profiling),
        }));
    }
    if cli.fixed_schedule()
        || cli.request_rate().is_some()
        || cli.request_rate_series().is_some()
        || cli.user_centric_rate().is_some()
    {
        // The CLI warmup is constructed (and discarded) ahead of the profiling
        // item so its authoring errors are reported at this position.
        if cli.has_warmup_trigger()? {
            let _ = cli_warmup_partial(cli, concurrency)?;
        }
        let mut replacement_cli = cli.clone();
        if cli.arrival_pattern().is_none()
            && cli.arrival_smoothness().is_none()
            && cli.request_rate_series().is_none()
        {
            let pattern = match config_profiling_kind {
                Some(PhaseKind::NeymanScott { .. }) => Some("neyman_scott"),
                Some(PhaseKind::BartlettLewis { .. }) => Some("bartlett_lewis"),
                Some(PhaseKind::Cox { .. }) => Some("cox"),
                _ => None,
            };
            if let Some(pattern) = pattern {
                replacement_cli.profiling.arrival_pattern =
                    AuthoredValue::Explicit(pattern.to_owned());
            }
        }
        let mut replacement_item =
            cli_profiling_item(&replacement_cli, request_count, rate_concurrency)?;
        if let Some(kind) = config_profiling_kind {
            let pattern = replacement_item
                .phase_type
                .explicit()
                .map(String::as_str)
                .unwrap_or("concurrency");
            ArrivalParameters::inherited(kind, pattern, false).fill_missing(&mut replacement_item);
        }
        let replacement = lower_phase_item(&replacement_item, Some(PhaseRole::Profiling))?;
        // Oracle `_apply_request_rate_type_override` parity: a scalar
        // `--request-rate` against a config-authored phase that already owns
        // a `rate` field edits the rate in place and keeps the discriminator —
        // for `user_centric`, `_preserve_user_centric_phase`
        // makes that explicit, since replacing the kind would silently drop
        // `users` and swap the closed-loop user model the config asked for.
        // Only the plain scalar spelling edits in place: the kind-selecting
        // flags (`--fixed-schedule`, `--user-centric-rate`,
        // `--request-rate-series`) and the arrival-pattern/smoothness knobs
        // keep their replacement semantics, as does a rate flag against a
        // `concurrency`/`fixed_schedule` phase (which transitions to poisson).
        let edit_rate_in_place = cli.request_rate().is_some()
            && cli.request_rate_series().is_none()
            && cli.user_centric_rate().is_none()
            && !cli.fixed_schedule()
            && cli.arrival_pattern().is_none()
            && cli.arrival_smoothness().is_none()
            && matches!(
                config_profiling_kind,
                Some(
                    PhaseKind::Poisson { .. }
                        | PhaseKind::Gamma { .. }
                        | PhaseKind::NeymanScott { .. }
                        | PhaseKind::BartlettLewis { .. }
                        | PhaseKind::Cox { .. }
                        | PhaseKind::Constant { .. }
                        | PhaseKind::UserCentric { .. }
                )
            );
        if edit_rate_in_place {
            let rate = match &replacement.kind {
                PhaseKind::Poisson { rate, .. }
                | PhaseKind::Gamma { rate, .. }
                | PhaseKind::NeymanScott { rate, .. }
                | PhaseKind::BartlettLewis { rate, .. }
                | PhaseKind::Cox { rate, .. }
                | PhaseKind::Constant { rate, .. }
                | PhaseKind::UserCentric { rate, .. } => *rate,
                PhaseKind::Concurrency { .. }
                | PhaseKind::FixedSchedule { .. }
                // `source_paced` authors no rate at all: the graph source sets
                // the pace, so a request rate has nothing to edit and the
                // source's own refusal owns the user-facing message.
                | PhaseKind::SourcePaced { .. } => {
                    bail!("--request-rate did not produce a rate-controlled phase")
                }
            };
            selected.push(profile(PhaseOverlay::Rate(rate)));
        } else {
            selected.push(profile(PhaseOverlay::Kind(AuthoredValue::Explicit(
                replacement.kind,
            ))));
        }
        if cli.request_rate_series().is_some() {
            selected.push(profile(PhaseOverlay::RateSeries(
                replacement.common.rate_series,
            )));
        } else if cli.request_rate().is_some() {
            selected.push(profile(PhaseOverlay::RateSeries(None)));
        }
    }
    let parameters = ArrivalParameters::from_item(&cli.profiling);
    if parameters.is_authored() {
        selected.push(profile(PhaseOverlay::ArrivalParameters(parameters)));
    }
    ensure!(
        !ArrivalParameters::from_item(&cli.warmup).is_authored()
            || config_has_warmup
            || cli.has_warmup_trigger()?,
        "warmup arrival parameters require a configured warmup or a warmup stop bound"
    );
    if config_has_warmup {
        let warmup = |overlay| SelectedPhaseOverlay {
            selector: PhaseSelector::Role(PhaseRole::Warmup),
            overlay,
        };
        if let Some(value) = cli.warmup_request_count() {
            selected.push(warmup(PhaseOverlay::Requests(Some(value))));
        }
        if let Some(value) = cli.warmup_duration()? {
            selected.push(warmup(PhaseOverlay::Duration(Some(value))));
        }
        if let Some(value) = cli.num_warmup_sessions() {
            selected.push(warmup(PhaseOverlay::Sessions(Some(value))));
        }
        if let Some(value) = cli.warmup_prefill_concurrency() {
            selected.push(warmup(PhaseOverlay::PrefillConcurrency(Some(value))));
        }
        if let Some(value) = cli.warmup_grace_period()? {
            selected.push(warmup(PhaseOverlay::GracePeriod(Some(value))));
        }
        if let Some(value) = cli.warmup_concurrency_ramp_duration()? {
            selected.push(warmup(PhaseOverlay::ConcurrencyRamp(Some(linear_ramp(
                value,
            )))));
        }
        if let Some(value) = cli.warmup_prefill_concurrency_ramp_duration()? {
            selected.push(warmup(PhaseOverlay::PrefillRamp(Some(linear_ramp(value)))));
        }
        if let Some(value) = cli.warmup_request_rate_ramp_duration()? {
            selected.push(warmup(PhaseOverlay::RateRamp(Some(linear_ramp(value)))));
        }
        if let Some(value) = cli.warmup_concurrency() {
            selected.push(warmup(PhaseOverlay::Concurrency(value)));
        }
        if let Some(rate) = cli.warmup_request_rate() {
            // Configured-warmup overrides keep an authored gamma smoothness
            // and never take the global `--arrival-smoothness`.
            selected.push(warmup(PhaseOverlay::RateScheduling {
                rate,
                pattern: cli.warmup_arrival_pattern().map(str::to_owned),
                concurrency: cli.warmup_concurrency(),
                parameters: ArrivalParameters::from_item(&cli.warmup),
            }));
        } else if let Some(pattern) = cli.warmup_arrival_pattern() {
            selected.push(warmup(PhaseOverlay::ArrivalPattern {
                pattern: pattern.to_owned(),
                smoothness: None,
                parameters: ArrivalParameters::from_item(&cli.warmup),
            }));
        }
        let parameters = ArrivalParameters::from_item(&cli.warmup);
        if parameters.is_authored() {
            selected.push(warmup(PhaseOverlay::ArrivalParameters(parameters)));
        }
    } else if cli.has_warmup_trigger()? {
        *prepended_warmup = Some(lower_phase_item(
            &cli_warmup_partial(cli, concurrency)?,
            Some(PhaseRole::Warmup),
        )?);
    }
    Ok(())
}

/// Capture the CLI phase layer's authored wire paths: the folded
/// items' declared `wire`/`cli_implied` leaves per selector, the kind the
/// layer's kind assembly wrote (a replaced kind carries every kind field, the
/// constructor fills the rest), and a CLI-created warmup's own fields. When
/// the layer builds the list itself (no `--config`), the CLI converter always
/// authors the built phases' identity fields and the profiling request bound.
fn capture_cli_phase_fields(
    fields: &mut std::collections::BTreeSet<String>,
    cli: &PhaseCliLayer,
    selected: &[SelectedPhaseOverlay],
    prepended_warmup: Option<&Phase>,
    base: PhaseLayerBase,
) {
    for (selector, item) in [("@profiling", &cli.profiling), ("@warmup", &cli.warmup)] {
        for path in item
            .authored_fields()
            .into_iter()
            .chain(item.cli_implied_fields(selector))
        {
            fields.insert(format!("phases.{selector}.{path}"));
        }
    }
    for selected_overlay in selected {
        match &selected_overlay.overlay {
            // The kind the CLI kind assembly wrote carries every kind field
            // (the constructor fills the rest); the arrival-pattern edit
            // restates its phase's type and smoothness. These value-shaped
            // overlays report their own paths.
            PhaseOverlay::Kind(AuthoredValue::Explicit(_))
            | PhaseOverlay::ArrivalPattern { .. } => {
                selected_overlay.authored_paths(fields);
            }
            _ => {}
        }
    }
    if let Some(warmup) = prepended_warmup {
        crate::resolve::options::input_config_provenance::capture_prepended_warmup(fields, warmup);
    }
    if base == PhaseLayerBase::CliOnly {
        for path in [
            "phases.*.name",
            "phases.*.kind",
            "phases.*.type",
            "phases.@profiling.requests",
        ] {
            fields.insert(path.to_owned());
        }
    }
}

/// The CLI layer's profiling item as a per-field partial: the folded CLI
/// surfaces plus the derived policies the deleted whole-list builder applied
/// (request-count auto-fill, the duration-gated grace default, cancellation,
/// kind selection). The shared lowering (`lower_phase_item`) builds the wire
/// item, so the CLI layer authors the same per-field operations the document
/// layer does.
///
/// Kind inputs the deleted builder's assembly dropped for the selected type
/// are cleared on the partial (`lower_phase_item` refuses them instead):
/// the wire item is unchanged, and the CLI validators keep owning the
/// rejections.
/// The CLI pattern-to-phase-type match, shared by the profiling and warmup
/// item constructors; the refusal names the flag the user typed.
fn cli_phase_type_for_pattern(pattern: &str, flag: &str) -> Result<&'static str> {
    match pattern {
        // The pinned CLI converter defaults concurrency_burst to Poisson
        // when a rate selects a rate-controlled profiling phase.
        "poisson" | "concurrency_burst" => Ok("poisson"),
        "gamma" => Ok("gamma"),
        "constant" => Ok("constant"),
        "neyman_scott" => Ok("neyman_scott"),
        "bartlett_lewis" => Ok("bartlett_lewis"),
        "cox" => Ok("cox"),
        other => {
            bail!(
                "{flag} must be one of: poisson, gamma, constant, concurrency_burst, neyman_scott, bartlett_lewis, cox; got {other}"
            )
        }
    }
}

fn cli_profiling_item(
    cli: &PhaseCliLayer,
    request_count: u64,
    rate_concurrency: Option<u32>,
) -> Result<PartialPhase> {
    let mut item = cli.profiling.clone();
    // Trace turns and source-paced graphs own their finite work. Inferring a
    // request cap from file records truncates nested multi-turn traces.
    if item.requests.explicit().is_none()
        && !cli.selects_source_paced()
        && !cli.fixed_schedule()
        && cli.benchmark_duration()?.is_none()
        && cli.num_conversations().is_none()
    {
        item.requests = AuthoredValue::Explicit(request_count);
    }
    // A grace period is a drain window on a duration-bounded phase: the
    // deleted builder dropped an authored grace period when no duration was
    // authored and filled the 30s default otherwise.
    if cli.benchmark_duration()?.is_some() {
        if item.grace_period.explicit().is_none() {
            item.grace_period = AuthoredValue::Explicit(ConfigDuration::Seconds(30.0));
        }
    } else {
        item.grace_period = AuthoredValue::Absent;
    }
    if let Some(rate) = cli.request_cancellation_rate() {
        item.cancellation = AuthoredValue::Explicit(Cancellation {
            rate,
            delay: cli.request_cancellation_delay().unwrap_or(0.0),
        });
    }
    // Kind selection: author the type discriminant and its inputs on the
    // partial; the lowering assembles the kind. The CLI-only selector knobs
    // (`fixed_schedule`, `user_centric_rate`, `arrival_pattern`) never reach
    // the wire item themselves.
    let rate_series = cli.request_rate_series();
    if cli.fixed_schedule() {
        item.phase_type = AuthoredValue::Explicit("fixed_schedule".to_owned());
        item.auto_offset = AuthoredValue::Explicit(
            cli.fixed_schedule_auto_offset()
                .unwrap_or(cli.fixed_schedule_start_offset().is_none()),
        );
        item.rate = AuthoredValue::Absent;
        item.rate_series = AuthoredValue::Absent;
        item.users = AuthoredValue::Absent;
        item.smoothness = AuthoredValue::Absent;
        if let Some(concurrency) = rate_concurrency {
            item.concurrency = AuthoredValue::Explicit(concurrency);
        }
    } else if let Some(rate) = cli.user_centric_rate() {
        item.phase_type = AuthoredValue::Explicit("user_centric".to_owned());
        item.rate = AuthoredValue::Explicit(rate);
        let users = cli
            .num_users()
            .context("--user-centric-rate and --num-users must be supplied together")?;
        item.users = AuthoredValue::Explicit(users);
        if let Some(concurrency) = rate_concurrency {
            item.concurrency = AuthoredValue::Explicit(concurrency);
        }
        item.auto_offset = AuthoredValue::Absent;
        item.start_offset = AuthoredValue::Absent;
        item.end_offset = AuthoredValue::Absent;
        item.smoothness = AuthoredValue::Absent;
    } else if cli.request_rate().is_some() || rate_series.is_some() {
        let pattern = cli
            .arrival_pattern()
            .unwrap_or(if cli.arrival_smoothness().is_some() {
                "gamma"
            } else if rate_series.is_some() {
                "constant"
            } else {
                "poisson"
            });
        let phase_type = cli_phase_type_for_pattern(pattern, "--arrival-pattern")?;
        item.phase_type = AuthoredValue::Explicit(phase_type.to_owned());
        // The kind's rate is the authored rate, else the series' initial qps
        // (the lowering's own fallback).
        if let Some(rate) = cli.request_rate() {
            item.rate = AuthoredValue::Explicit(rate);
        }
        if let Some(concurrency) = rate_concurrency {
            item.concurrency = AuthoredValue::Explicit(concurrency);
        }
        item.auto_offset = AuthoredValue::Absent;
        item.start_offset = AuthoredValue::Absent;
        item.end_offset = AuthoredValue::Absent;
        item.users = AuthoredValue::Absent;
        if phase_type != "gamma" {
            // The deleted builder silently dropped an authored smoothness on
            // non-gamma types; clear it so the lowering's inapplicable-field
            // refusal does not fire.
            item.smoothness = AuthoredValue::Absent;
        }
    } else if cli.selects_source_paced() {
        // Source-paced graph load: the `generated_agent` profile's `[load]`
        // section sets the arrival pace, so the CLI-only lowering writes
        // `source_paced` rather than the `concurrency` default. Decided here,
        // from the authored values and before any default is applied, so the
        // `concurrency: 1` default never fires for this source. An authored `--arrival-pattern` suppresses
        // this and falls
        // through to the `concurrency` arm, which the source's own validation
        // then refuses. An authored `--concurrency` does not suppress it: it
        // is this kind's stream-count override and stays on the partial for
        // `PhaseKind::SourcePaced { concurrency }`.
        ensure!(
            cli.arrival_smoothness().is_none(),
            "--arrival-smoothness requires --arrival-pattern gamma"
        );
        item.phase_type = AuthoredValue::Explicit("source_paced".to_owned());
        item.rate = AuthoredValue::Absent;
        item.rate_series = AuthoredValue::Absent;
        item.users = AuthoredValue::Absent;
        item.smoothness = AuthoredValue::Absent;
        item.auto_offset = AuthoredValue::Absent;
        item.start_offset = AuthoredValue::Absent;
        item.end_offset = AuthoredValue::Absent;
        // The raw authored concurrency stays on the partial: the kind reads it
        // back as its optional stream-count override, and the source owns the
        // pace.
    } else {
        // Valid ordinary patterns do not select a rate phase without a rate;
        // enum validation above still refuses unknown strings.
        ensure!(
            cli.arrival_smoothness().is_none(),
            "--arrival-smoothness requires --arrival-pattern gamma"
        );
        item.phase_type = AuthoredValue::Explicit("concurrency".to_owned());
        item.rate = AuthoredValue::Absent;
        item.rate_series = AuthoredValue::Absent;
        item.users = AuthoredValue::Absent;
        item.smoothness = AuthoredValue::Absent;
        item.auto_offset = AuthoredValue::Absent;
        item.start_offset = AuthoredValue::Absent;
        item.end_offset = AuthoredValue::Absent;
        // The raw authored concurrency stays on the partial; the lowering's
        // concurrency arm applies the default of 1.
    }
    Ok(item)
}

/// The CLI-created warmup item as a per-field partial: its stop bounds and
/// warmup knobs come from the warmup surfaces, and every warmup knob left
/// unauthored inherits the matching profiling CLI surface (prefill
/// concurrency, ramps, rate, arrival pattern, and a single-valued
/// concurrency). The shared lowering (`lower_phase_item`, under the
/// `warmup` placement) builds the wire item.
fn cli_warmup_partial(cli: &PhaseCliLayer, profiling_concurrency: u32) -> Result<PartialPhase> {
    let mut item = cli.warmup.clone();
    if item.prefill_concurrency.explicit().is_none() {
        item.prefill_concurrency = cli.profiling.prefill_concurrency.clone();
    }
    if item.concurrency_ramp.explicit().is_none() {
        item.concurrency_ramp = cli.profiling.concurrency_ramp.clone();
    }
    if item.prefill_ramp.explicit().is_none() {
        item.prefill_ramp = cli.profiling.prefill_ramp.clone();
    }
    if item.rate_ramp.explicit().is_none()
        && (cli.warmup_request_rate().is_some()
            || !cli
                .context
                .as_ref()
                .is_some_and(|context| context.adaptive_rate_seeded))
    {
        item.rate_ramp = cli.profiling.rate_ramp.clone();
    }
    let inherited_profiling_concurrency = cli.single_concurrency().unwrap_or_else(|| {
        if cli.concurrency().is_some() {
            1
        } else {
            profiling_concurrency
        }
    });
    let rate = cli.warmup_request_rate().or_else(|| {
        if cli
            .context
            .as_ref()
            .is_some_and(|context| context.adaptive_rate_seeded)
        {
            None
        } else {
            cli.request_rate()
        }
    });
    if let Some(rate) = rate {
        let rate_concurrency = cli
            .warmup_concurrency()
            .or_else(|| cli.single_concurrency());
        let pattern = cli
            .warmup_arrival_pattern()
            .or(cli.arrival_pattern())
            .unwrap_or("poisson");
        let phase_type = cli_phase_type_for_pattern(pattern, "--warmup-arrival-pattern")?;
        let mut inherited = ArrivalParameters::from_item(&cli.profiling);
        if !matches!(phase_type, "neyman_scott" | "bartlett_lewis") {
            inherited.cluster_size = None;
            inherited.cluster_span = None;
        }
        if phase_type != "cox" {
            inherited.intensity_shape = None;
            inherited.intensity_interval = None;
        }
        inherited.fill_missing(&mut item);
        item.phase_type = AuthoredValue::Explicit(phase_type.to_owned());
        item.rate = AuthoredValue::Explicit(rate);
        if let Some(concurrency) = rate_concurrency {
            item.concurrency = AuthoredValue::Explicit(concurrency);
        }
        if phase_type == "gamma" {
            // The warmup inherits the global arrival smoothness (there is no
            // warmup-scoped knob).
            if let Some(smoothness) = cli.arrival_smoothness() {
                item.smoothness = AuthoredValue::Explicit(smoothness);
            }
        } else {
            item.smoothness = AuthoredValue::Absent;
        }
    } else if cli.source_paced_dataset()
        && cli.warmup_concurrency().is_none()
        && cli.warmup_arrival_pattern().is_none()
    {
        // A `generated_agent` warmup phase is `source_paced` too: the profile's
        // `[load]` section sets the pace, so an authored `--warmup-duration`,
        // `--warmup-request-count` or `--num-warmup-sessions` lowers to
        // `source_paced` rather than the `concurrency` default, and its own
        // request or session count (or duration) bounds it.
        // `--warmup-concurrency` and `--warmup-request-rate` deliberately keep
        // the ordinary lowering below, which the source's own validation then
        // refuses.
        item.phase_type = AuthoredValue::Explicit("source_paced".to_owned());
        // `source_paced` authors no concurrency; the source owns the pace.
        item.concurrency = AuthoredValue::Absent;
        item.rate = AuthoredValue::Absent;
        item.smoothness = AuthoredValue::Absent;
    } else {
        item.phase_type = AuthoredValue::Explicit("concurrency".to_owned());
        item.concurrency = AuthoredValue::Explicit(
            cli.warmup_concurrency()
                .unwrap_or(inherited_profiling_concurrency),
        );
        item.rate = AuthoredValue::Absent;
        item.smoothness = AuthoredValue::Absent;
    }
    Ok(item)
}

#[cfg(test)]
mod clustered_arrival_authoring_tests {
    use super::*;

    fn cli(pattern: &str) -> PhaseCliLayer {
        PhaseCliLayer {
            profiling: PartialPhase {
                arrival_pattern: AuthoredValue::Explicit(pattern.to_owned()),
                rate: AuthoredValue::Explicit(12.0),
                ..PartialPhase::default()
            },
            context: Some(PhaseCliContext::default()),
            ..PhaseCliLayer::default()
        }
    }

    fn lower(cli: &PhaseCliLayer) -> Result<Vec<Phase>> {
        let mut phases = vec![default_phase()];
        lower_cli_phases(&mut phases, false, cli, None)?;
        Ok(phases)
    }

    #[test]
    fn new_patterns_have_explicit_core_defaults_and_no_rate_remains_inert() {
        for (pattern, fields) in [
            (
                "neyman_scott",
                [("cluster_size", 10.0), ("cluster_span", 1.0)],
            ),
            (
                "bartlett_lewis",
                [("cluster_size", 10.0), ("cluster_span", 1.0)],
            ),
            (
                "cox",
                [("intensity_shape", 1.0), ("intensity_interval", 1.0)],
            ),
        ] {
            let mut cli = cli(pattern);
            let phases = lower(&cli).expect("new rate phase lowers");
            let value = serde_json::to_value(&phases[0]).expect("serialize phase");
            assert_eq!(value["type"], pattern);
            assert_eq!(value["rate"], 12.0);
            for (field, expected) in fields {
                assert_eq!(value[field], expected);
            }
            cli.profiling.rate = AuthoredValue::Absent;
            assert!(matches!(
                lower(&cli).expect("pattern is inert")[0].kind,
                PhaseKind::Concurrency { .. }
            ));
        }
    }

    #[test]
    fn parameters_require_the_matching_rate_phase_and_valid_domain() {
        for pattern in ["neyman_scott", "bartlett_lewis", "cox", "poisson"] {
            let mut cli = cli(pattern);
            cli.profiling.cluster_size = AuthoredValue::Explicit(2.0);
            if matches!(pattern, "neyman_scott" | "bartlett_lewis") {
                lower(&cli).expect("cluster parameter applies");
            } else {
                assert!(
                    lower(&cli)
                        .expect_err("irrelevant parameter")
                        .to_string()
                        .contains("cluster_size")
                );
            }
            cli.profiling.rate = AuthoredValue::Absent;
            assert!(
                lower(&cli)
                    .expect_err("parameter without rate")
                    .to_string()
                    .contains("rate-controlled")
            );
        }
        for (pattern, value) in [
            ("neyman_scott", 0.0),
            ("neyman_scott", f64::NAN),
            ("bartlett_lewis", 0.5),
            ("bartlett_lewis", f64::INFINITY),
        ] {
            let mut cli = cli(pattern);
            cli.profiling.cluster_size = AuthoredValue::Explicit(value);
            assert!(lower(&cli).is_err(), "{pattern}: {value}");
        }
        for value in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            for field in ["span", "shape", "interval"] {
                let mut cli = cli(if field == "span" {
                    "neyman_scott"
                } else {
                    "cox"
                });
                match field {
                    "span" => cli.profiling.cluster_span = AuthoredValue::Explicit(value),
                    "shape" => cli.profiling.intensity_shape = AuthoredValue::Explicit(value),
                    _ => cli.profiling.intensity_interval = AuthoredValue::Explicit(value),
                }
                assert!(lower(&cli).is_err(), "{field}: {value}");
            }
        }
    }

    #[test]
    fn warmup_inherits_matching_shape_and_explicit_overrides_are_isolated() {
        for pattern in ["neyman_scott", "bartlett_lewis", "cox"] {
            let mut cli = cli(pattern);
            cli.warmup.requests = AuthoredValue::Explicit(2);
            if pattern == "cox" {
                cli.profiling.intensity_shape = AuthoredValue::Explicit(3.0);
                cli.profiling.intensity_interval = AuthoredValue::Explicit(4.0);
                cli.warmup.intensity_interval = AuthoredValue::Explicit(0.5);
            } else {
                cli.profiling.cluster_size = AuthoredValue::Explicit(3.0);
                cli.profiling.cluster_span = AuthoredValue::Explicit(4.0);
                cli.warmup.cluster_span = AuthoredValue::Explicit(0.5);
            }
            let phases = lower(&cli).expect("warmup inherits rate and shape");
            let warmup = serde_json::to_value(&phases[0]).unwrap();
            let profiling = serde_json::to_value(&phases[1]).unwrap();
            let (shape, span) = if pattern == "cox" {
                ("intensity_shape", "intensity_interval")
            } else {
                ("cluster_size", "cluster_span")
            };
            assert_eq!(warmup["type"], pattern);
            assert_eq!(warmup[shape], 3.0);
            assert_eq!(warmup[span], 0.5);
            assert_eq!(profiling[span], 4.0);
            cli.warmup.requests = AuthoredValue::Absent;
            assert!(lower(&cli).is_err(), "orphan warmup parameter must reject");
        }
    }

    #[test]
    fn yaml_accepts_scalar_and_series_for_each_new_type_and_rejects_irrelevant_fields() {
        for pattern in ["neyman_scott", "bartlett_lewis", "cox"] {
            let shape = if pattern == "cox" {
                "intensity_shape: 2, intensity_interval: 0.5"
            } else {
                "cluster_size: 2, cluster_span: 0.5"
            };
            for rate in ["rate: 12", "rate_series: [[0, 12], [1, 20]]"] {
                let source = format!(
                    "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {{url: http://127.0.0.1:8000}}\n  dataset: {{type: synthetic, entries: 4, prompts: {{isl: 8, osl: 4}}}}\n  profiling: {{type: {pattern}, {rate}, {shape}, requests: 4}}\n"
                );
                crate::resolve::config::render::parse_config_v2_partial_source(&source)
                    .unwrap_or_else(|error| panic!("{pattern} / {rate}: {error:#}"));
            }
        }
        let source = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {url: http://127.0.0.1:8000}\n  dataset: {type: synthetic, entries: 4, prompts: {isl: 8, osl: 4}}\n  profiling: {type: cox, rate: 12, cluster_span: 1, requests: 4}\n";
        let error = crate::resolve::config::render::parse_config_v2_partial_source(source)
            .expect_err("irrelevant YAML field rejects");
        assert!(format!("{error:#}").contains("cluster_span"));
    }
}

#[cfg(test)]
mod source_paced_lowering_tests {
    use super::*;

    fn cli_layer(source_paced_dataset: bool) -> PhaseCliLayer {
        PhaseCliLayer {
            context: Some(PhaseCliContext {
                source_paced_dataset,
                ..PhaseCliContext::default()
            }),
            ..PhaseCliLayer::default()
        }
    }

    /// Lower the CLI-only layer (no config-authored phase list) and return the
    /// profiling phase's kind.
    fn lowered_kind(cli: PhaseCliLayer) -> PhaseKind {
        let mut phases = vec![default_phase()];
        lower_cli_phases(&mut phases, false, &cli, None).expect("the CLI layer lowers");
        assert_eq!(phases.len(), 1, "the CLI layer authors one profiling phase");
        assert_eq!(phases[0].common.name, "profiling");
        phases[0].kind.clone()
    }

    /// The documented journey: a `generated_agent` dataset with no authored
    /// phase kind, rate or rate series lowers to `source_paced` rather than the
    /// `concurrency: 1` default.
    #[test]
    fn a_generated_agent_dataset_lowers_to_source_paced() {
        assert!(matches!(
            lowered_kind(cli_layer(true)),
            PhaseKind::SourcePaced { .. }
        ));
    }

    #[test]
    fn another_dataset_keeps_the_concurrency_default() {
        assert!(matches!(
            lowered_kind(cli_layer(false)),
            PhaseKind::Concurrency { concurrency: 1 }
        ));
    }

    /// An authored `--concurrency` is the `source_paced` kind's stream-count
    /// override, not a competing phase kind: it lowers into the kind rather
    /// than suppressing the lowering, so the flag reaches the source and the
    /// run is not refused.
    #[test]
    fn an_authored_concurrency_lowers_into_the_source_paced_kind() {
        let mut cli = cli_layer(true);
        cli.profiling.concurrency = AuthoredValue::Explicit(4);
        assert!(matches!(
            lowered_kind(cli),
            PhaseKind::SourcePaced {
                concurrency: Some(4)
            }
        ));
    }

    /// With no authored `--concurrency` the kind carries no override, so the
    /// profile's own `concurrent_sessions` stands.
    #[test]
    fn an_unauthored_concurrency_leaves_the_source_paced_override_absent() {
        assert!(matches!(
            lowered_kind(cli_layer(true)),
            PhaseKind::SourcePaced { concurrency: None }
        ));
    }

    /// An authored rate selects its own kind; the source refuses it by name.
    #[test]
    fn an_authored_request_rate_suppresses_the_source_paced_lowering() {
        let mut cli = cli_layer(true);
        cli.profiling.rate = AuthoredValue::Explicit(12.0);
        assert!(matches!(lowered_kind(cli), PhaseKind::Poisson { .. }));
    }

    /// An authored arrival pattern is a pacing choice, not the source's; it
    /// suppresses the lowering too rather than being silently dropped.
    #[test]
    fn an_authored_arrival_pattern_suppresses_the_source_paced_lowering() {
        let mut cli = cli_layer(true);
        cli.profiling.arrival_pattern = AuthoredValue::Explicit("poisson".to_owned());
        assert!(matches!(
            lowered_kind(cli),
            PhaseKind::Concurrency { concurrency: 1 }
        ));
    }
}
