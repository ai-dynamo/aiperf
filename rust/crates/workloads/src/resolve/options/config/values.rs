// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared value grammars of the canonical option owners.
//!
//! The parsers, coercions and bounded reads an option's CLI and Config-v2
//! surfaces both apply: the owners' generated fragments name them as value
//! parsers and transforms, and the command host's profile compiler applies the
//! same grammars to its own sections, so each grammar has exactly this one
//! definition.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

use aiperf_core::config::authoring::value::AuthoredValue;
use aiperf_core::config::model::dataset::Distribution;
use aiperf_core::config::model::dataset::{
    CacheBust, CacheBustTarget, ContextMode, RecordedAgentSourceFormat, SeqDistEntry,
};
use aiperf_core::config::model::phase::{Phase, PhaseKind, PhaseRole, Ramp, infer_phase_role};
use aiperf_core::config::model::rate_series::{RateSeries, RateSeriesPoint};
use aiperf_core::config::model::telemetry::GpuTelemetryConfig;
use aiperf_core::cpython_compat::repr::value_str;
use aiperf_core::fsio::compression::FrameEncoding;
use aiperf_core::model::metrics::{CATALOG, MetricFlags, MetricType};
use aiperf_core::rng::dist::probability_sum_is_close;
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

use crate::resolve::options::canonical_options::phase::ConfigRateSeries;

/// Verbatim oracle placeholder-tokenizer warning body, shared by every frontend that
/// derives a tokenizer from a placeholder-looking model name so the wording
/// cannot drift between arms. Emitters prepend their own channel prefix
/// (profile: `tracing::warn!`; chat: `WARNING: ` on stderr).
pub fn placeholder_tokenizer_warning(model: &str) -> String {
    format!(
        "Model name '{model}' looks like a placeholder; defaulting \
         tokenizer to 'builtin' (tiktoken o200k_base). \
         Pass --tokenizer <name> to override."
    )
}

/// Let the named scenario supply its registry-owned timing mode and default
/// profiling duration only when the profiling phase did not author its own.
/// An authored value stays intact for the runtime scenario-lock validator to
/// accept or reject; scenario selection is never a second source-specific
/// default bag.
pub fn apply_scenario_timing_mode(phases: &mut [Phase], scenario: Option<&str>) {
    let Some(spec) = scenario.and_then(crate::agentx::scenario::get_scenario) else {
        return;
    };
    for phase in phases {
        // Oracle parity: the canonical-name match is exact
        // and case-sensitive, so a case-variant name with no kind stays
        // kindless and inherits nothing; the runtime scenario-lock validator
        // then refuses such a phase if it would run as profiling.
        if matches!(
            infer_phase_role(&phase.common.name, phase.common.kind),
            Some(PhaseRole::Profiling)
        ) {
            phase
                .common
                .timing_mode
                .get_or_insert_with(|| spec.timing_mode.clone());
            if let Some(seconds) = spec.default_benchmark_duration_seconds
                && phase.common.duration.is_none()
            {
                phase.common.duration = Some(seconds as f64);
                phase.common.grace_period.get_or_insert(30.0);
            }
        }
    }
}

/// The oracle's extra-inputs scalar coercion
/// (`coerce_value`): case-insensitive
/// `true`/`false` become booleans, `none`/`null` becomes null, plain
/// integers (no leading zeros, `-0` included) become ints, and single-dot
/// digit strings (`.5`, `5.`, `-2.5`) become floats. Everything else —
/// scientific notation, quoted strings, array/object literals — stays a
/// string (shorthand accepts no JSON forms).
/// Python's arbitrary-precision ints beyond u64 stay strings here rather
/// than lose precision, and its Unicode-digit `isdigit` is intentionally
/// ASCII (neither edge has a benchmark authoring).
pub fn coerce_extra_value(value: &str) -> Value {
    match value.to_ascii_lowercase().as_str() {
        "true" => return Value::Bool(true),
        "false" => return Value::Bool(false),
        "none" | "null" => return Value::Null,
        _ => {}
    }
    let digits = value.strip_prefix('-').unwrap_or(value);
    let is_int = !digits.is_empty()
        && digits.bytes().all(|byte| byte.is_ascii_digit())
        && (!digits.starts_with('0') || digits == "0");
    if is_int {
        return value.parse::<i64>().map(Value::from).unwrap_or_else(|_| {
            value
                .parse::<u64>()
                .map(Value::from)
                .unwrap_or_else(|_| Value::String(value.to_owned()))
        });
    }
    let is_float = value.matches('.').count() == 1
        && digits.bytes().any(|byte| byte.is_ascii_digit())
        && digits
            .bytes()
            .all(|byte| byte.is_ascii_digit() || byte == b'.');
    if is_float {
        return value
            .parse::<f64>()
            .ok()
            .and_then(serde_json::Number::from_f64)
            .map(Value::Number)
            .unwrap_or_else(|| Value::String(value.to_owned()));
    }
    Value::String(value.to_owned())
}

/// Cyclopts boolean conversion for `--flag[=value]` leaf switches (oracle):
/// case-insensitive, false ∈ {no,n,0,false,f}, true ∈
/// {yes,y,1,true,t}; anything else fails closed naming the value.
pub fn parse_cyclopts_bool(value: &str) -> std::result::Result<bool, String> {
    match value.to_ascii_lowercase().as_str() {
        "no" | "n" | "0" | "false" | "f" => Ok(false),
        "yes" | "y" | "1" | "true" | "t" => Ok(true),
        _ => Err(format!("unable to convert \"{value}\" into bool")),
    }
}

/// Compile the public telemetry token list into the closed native policy,
/// classifying items like the Python oracle's `_classify_gpu_telemetry_items`.
pub fn gpu_telemetry_from_args(values: &Option<Vec<String>>) -> Result<Option<GpuTelemetryConfig>> {
    const LOCAL_COLLECTORS: [&str; 2] = ["amdsmi", "pynvml"];
    let Some(values) = values else {
        return Ok(None);
    };
    let mut config = GpuTelemetryConfig {
        enabled: true,
        ..GpuTelemetryConfig::default()
    };
    for value in values {
        let lowered = value.to_lowercase();
        if let Some(selected) = LOCAL_COLLECTORS
            .iter()
            .copied()
            .find(|keyword| *keyword == lowered)
        {
            let current_is_local = LOCAL_COLLECTORS.contains(&config.collector.as_str());
            ensure!(
                !current_is_local || config.collector == selected,
                "Conflicting local GPU telemetry collectors: '{}' and '{selected}'. Choose exactly one.",
                config.collector
            );
            config.collector = selected.to_owned();
        } else if lowered == "dashboard" {
            config.mode = "realtime_dashboard".to_owned();
        } else if value.ends_with(".csv") {
            ensure!(
                std::path::Path::new(value).exists(),
                "GPU metrics file not found: {value}"
            );
            config.metrics_file = Some(value.clone());
        } else if value.starts_with("http") || value.contains(':') {
            config.urls.push(value.clone());
        } else {
            bail!(
                "Invalid GPU telemetry item: {value}. Valid options are: {}, 'dashboard', '.csv' file, and URLs.",
                LOCAL_COLLECTORS
                    .iter()
                    .map(|keyword| format!("'{keyword}'"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
    }
    Ok(Some(config))
}

/// Insert one coerced header value: the oracle's
/// `dict[str, str]` headers model refuses coerced non-string values
/// (exit 1), so a number, boolean, null, array, or object is a content
/// refusal while string values land verbatim.
pub fn insert_coerced_header(
    headers: &mut aiperf_core::model::exchange::headers::HeaderList,
    name: &str,
    value: Value,
) -> Result<()> {
    match value {
        Value::String(text) => {
            headers.insert(name.to_owned(), text);
            Ok(())
        }
        other => {
            let kind = match &other {
                Value::Null => "null",
                Value::Bool(_) => "a boolean",
                Value::Number(_) => "a number",
                Value::Array(_) => "an array",
                Value::Object(_) => "an object",
                Value::String(_) => "a string",
            };
            anyhow::bail!("--header {name}: value must remain a string, got {kind}")
        }
    }
}

/// The oracle's `_parse_mlflow_tags` runs
/// the shared tuple-list parser, trims keys, silently drops empty keys, and
/// renders values with Python `str()` — so `b:true` uploads as `True` and
/// `x:none` as `None`.
pub fn parse_mlflow_tags(values: &[String]) -> Result<BTreeMap<String, String>> {
    let mut tags = BTreeMap::new();
    for (tag_index, token) in values.iter().enumerate() {
        if token.starts_with('{') {
            let parsed: serde_json::Map<String, Value> =
                serde_json::from_str(token).map_err(|error| {
                    aiperf_core::terminal::output::usage_error(format!(
                        "--mlflow-tag input <redacted> is not valid JSON (occurrence {}, line {}, column {})",
                        tag_index + 1, error.line(), error.column()
                    ))
                })?;
            // Oracle `_parse_str_as_tuple_list`: the `{` branch applies no
            // `coerce_value`; `str()` renders the verbatim JSON value.
            for (key, value) in parsed {
                insert_mlflow_tag(&mut tags, &key, &value);
            }
            continue;
        }
        for pair in token.split(',') {
            let (key, value) = pair.split_once(':').ok_or_else(|| {
                aiperf_core::terminal::output::usage_error(format!(
                    "--mlflow-tag requires KEY:VALUE or a JSON object; input <redacted> (occurrence {})",
                    tag_index + 1
                ))
            })?;
            insert_mlflow_tag(&mut tags, key, &coerce_extra_value(value.trim()));
        }
    }
    Ok(tags)
}

/// Insert one MLflow tag: keys trim and empty keys drop silently (oracle);
/// values render with Python `str()` forms.
fn insert_mlflow_tag(tags: &mut BTreeMap<String, String>, key: &str, value: &Value) {
    let key = key.trim();
    if key.is_empty() {
        return;
    }
    tags.insert(key.to_owned(), value_str(value));
}

pub fn recorded_agent_source_format(value: &str) -> Result<RecordedAgentSourceFormat> {
    value
        .parse::<RecordedAgentSourceFormat>()
        .map_err(|error| anyhow::anyhow!(error.to_string()))
}

pub fn normalize_sample_rate_khz(rate: f64) -> f64 {
    if rate > 96.0 { rate / 1_000.0 } else { rate }
}

pub fn parse_random_corpus_style(
    value: &str,
) -> Result<aiperf_core::config::model::random_range::RandomCorpusStyle> {
    // The oracle resolves through `_normalize_name` (lowercase, `-` -> `_`).
    match aiperf_core::registry::registry_id::normalize_ident(value).as_str() {
        "vllm" => Ok(aiperf_core::config::model::random_range::RandomCorpusStyle::Vllm),
        "sglang" => Ok(aiperf_core::config::model::random_range::RandomCorpusStyle::Sglang),
        _ => bail!("--random-corpus-style must be vllm or sglang"),
    }
}

pub fn parse_random_range_ratio(
    value: &str,
    style: aiperf_core::config::model::random_range::RandomCorpusStyle,
) -> Result<aiperf_core::config::model::random_range::RandomRangeRatioInput> {
    use aiperf_core::config::model::random_range::{RandomCorpusStyle, RandomRangeRatioInput};
    if let Ok(value) = value.trim().parse::<f64>() {
        ensure!(value.is_finite(), "--random-range-ratio must be finite");
        return Ok(RandomRangeRatioInput::Same(value));
    }
    ensure!(
        style == RandomCorpusStyle::Vllm,
        "--random-range-ratio must be a plain float for sglang"
    );
    let value: Value = serde_json::from_str(value)
        .context("--random-range-ratio must be a float or JSON object")?;
    let object = value
        .as_object()
        .context("--random-range-ratio JSON value must be an object")?;
    ensure!(
        object.len() == 2 && object.contains_key("input") && object.contains_key("output"),
        "--random-range-ratio JSON object requires only input and output"
    );
    let input = object["input"]
        .as_f64()
        .context("random input ratio must be numeric")?;
    let output = object["output"]
        .as_f64()
        .context("random output ratio must be numeric")?;
    ensure!(
        input.is_finite() && output.is_finite(),
        "random range ratios must be finite"
    );
    Ok(RandomRangeRatioInput::Split { input, output })
}

/// Combine a public-dataset option key with an explicitly-authored value
/// using the same explicit-always-wins provenance rule as
/// [`AuthoredValue::overlay`] — the combiner used throughout this crate to
/// resolve CLI/config precedence. A later call always wins over an earlier
/// one; neither side errors on collision.
pub fn overlay_dataset_option(
    options: &mut serde_json::Map<String, Value>,
    key: &str,
    explicit: Option<Value>,
) {
    let existing = options
        .remove(key)
        .map(AuthoredValue::Explicit)
        .unwrap_or(AuthoredValue::Absent);
    let incoming = explicit
        .map(AuthoredValue::Explicit)
        .unwrap_or(AuthoredValue::Absent);
    if let AuthoredValue::Explicit(value) = existing.overlay(incoming) {
        options.insert(key.to_owned(), value);
    }
}

/// Read `--system-prompt-file` under the oracle's `safe_read_template_path`
/// policy: expand `~` and reject any
/// symlinked path component, failing closed. The native read keeps its
/// O_NOFOLLOW leaf open and 1 MiB bound on top of the oracle policy.
pub fn read_system_prompt_file(path: &Path) -> Result<String> {
    const MAX_SYSTEM_PROMPT_BYTES: u64 = 1024 * 1024;
    let path = expand_cli_read_path(path, "system prompt file")?;
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_CLOEXEC | libc::O_NOFOLLOW);
    }
    let mut file = options
        .open(&path)
        .with_context(|| format!("open system prompt file {}", path.display()))?;
    let metadata = file
        .metadata()
        .with_context(|| format!("inspect system prompt file {}", path.display()))?;
    ensure!(
        metadata.is_file(),
        "system prompt file {} is not a regular file",
        path.display()
    );
    ensure!(
        metadata.len() <= MAX_SYSTEM_PROMPT_BYTES,
        "system prompt file {} exceeds {MAX_SYSTEM_PROMPT_BYTES} bytes",
        path.display()
    );
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    Read::by_ref(&mut file)
        .take(MAX_SYSTEM_PROMPT_BYTES + 1)
        .read_to_end(&mut bytes)
        .with_context(|| format!("read system prompt file {}", path.display()))?;
    ensure!(
        bytes.len() as u64 <= MAX_SYSTEM_PROMPT_BYTES,
        "system prompt file {} exceeds {MAX_SYSTEM_PROMPT_BYTES} bytes",
        path.display()
    );
    String::from_utf8(bytes)
        .with_context(|| format!("system prompt file {} is not UTF-8", path.display()))
}

pub fn linear_ramp(duration: f64) -> Ramp {
    Ramp {
        duration,
        strategy: "linear".to_owned(),
    }
}

pub fn load_request_rate_series(path: &std::path::Path) -> Result<RateSeries> {
    // Oracle parity: rate-series JSON files go through
    // `safe_read_template_path`, which expands
    // `~` and rejects symlinked path components, failing closed. The bounded
    // no-follow read stays on top of the oracle policy.
    let path = expand_cli_read_path(path, "request-rate series")?;
    let text = read_bounded_regular_file(&path, "request-rate series")?;
    RateSeries::from_json_str(&text)
}

/// Resolve an authored [`ConfigRateSeries`] to the typed series:
/// path forms load through the same bounded no-follow read as the CLI flag;
/// point forms validate through the shared points validator (the oracle's
/// `_validate_points`); `{path, points}` together refuse (oracle
/// `load_path_points`).
pub fn resolve_config_rate_series(authored: &ConfigRateSeries) -> Result<RateSeries> {
    match authored {
        ConfigRateSeries::Path(path) => load_request_rate_series(path),
        ConfigRateSeries::Points(points) => validated_rate_series(points.clone()),
        ConfigRateSeries::Structured { path, points } => {
            // Unknown members already refused at decode (shape
            // dispatch with deny_unknown_fields).
            let points = points.clone().unwrap_or_default();
            match (path, points.is_empty()) {
                (Some(path), true) => load_request_rate_series(path),
                (Some(_), false) => {
                    bail!("rateSeries.path and rateSeries.points are mutually exclusive")
                }
                // The oracle's empty-points case falls through to
                // `_validate_points`, so the refusal is the shared
                // at-least-two-points message.
                (None, _) => validated_rate_series(points),
            }
        }
    }
}

/// Validate authored points through the shared validator (the oracle's
/// `_validate_points`: ≥2, finite, non-negative time, positive qps, strictly
/// increasing).
pub fn validated_rate_series(points: Vec<RateSeriesPoint>) -> Result<RateSeries> {
    let series = RateSeries { points };
    series.validate()?;
    Ok(series)
}

pub fn parse_goodput_slos(values: &[String]) -> Result<serde_json::Map<String, Value>> {
    let mut slos = serde_json::Map::new();
    for authored in values.iter().flat_map(|value| value.split_whitespace()) {
        let (metric_tag, threshold) = authored
            .split_once(':')
            .with_context(|| format!("--goodput entry {authored:?} must be KEY:VALUE"))?;
        ensure!(
            !metric_tag.is_empty(),
            "--goodput metric tag must not be empty"
        );
        let metric = CATALOG
            .iter()
            .find(|metric| metric.tag.as_str() == metric_tag)
            .with_context(|| format!("unknown --goodput metric {metric_tag:?}"))?;
        ensure!(
            metric.kind == MetricType::Record
                && !metric.flags.contains(MetricFlags::NO_INDIVIDUAL_RECORDS),
            "--goodput metric {metric_tag:?} does not produce one value per request"
        );
        let threshold = threshold
            .parse::<f64>()
            .with_context(|| format!("--goodput threshold for {metric_tag:?} must be numeric"))?;
        ensure!(
            threshold.is_finite(),
            "--goodput threshold for {metric_tag:?} must be finite"
        );
        slos.insert(metric_tag.to_owned(), Value::from(threshold));
    }
    Ok(slos)
}

pub fn parse_sequence_distribution(value: &str) -> Result<Vec<SeqDistEntry>> {
    let entries = value
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(';')
        .filter(|entry| !entry.trim().is_empty())
        .map(|entry| {
            let (pair, probability) = entry
                .trim()
                .trim_matches(|character| matches!(character, '(' | ')'))
                .split_once(':')
                .context("--sequence-distribution entries require ISL,OSL:PROBABILITY")?;
            let (isl, osl) = pair
                .split_once(',')
                .context("--sequence-distribution entries require ISL,OSL:PROBABILITY")?;
            let parse_length = |field: &str, value: &str| -> Result<Distribution> {
                let (mean, stddev) = match value.trim().split_once('|') {
                    Some((mean, stddev)) => (mean, Some(stddev)),
                    None => (value, None),
                };
                let mean: f64 = mean.trim().parse().with_context(|| {
                    format!("--sequence-distribution {field} mean must be numeric")
                })?;
                let stddev = stddev
                    .map(|stddev| {
                        stddev.trim().parse().with_context(|| {
                            format!("--sequence-distribution {field} stddev must be numeric")
                        })
                    })
                    .transpose()?;
                ensure!(
                    mean.is_finite() && stddev.is_none_or(f64::is_finite),
                    "--sequence-distribution values must be finite"
                );
                Ok(Distribution {
                    mean: Some(mean),
                    stddev,
                    ..Distribution::default()
                })
            };
            let probability: f64 = probability
                .trim()
                .parse()
                .context("--sequence-distribution probability must be numeric")?;
            ensure!(
                probability.is_finite() && (0.0..=100.0).contains(&probability),
                "--sequence-distribution probability must be between 0 and 100"
            );
            Ok(SeqDistEntry {
                isl: parse_length("ISL", isl)?,
                osl: parse_length("OSL", osl)?,
                probability,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        !entries.is_empty(),
        "--sequence-distribution requires at least one entry"
    );
    let probability_sum: f64 = entries.iter().map(|entry| entry.probability).sum();
    ensure!(
        probability_sum_is_close(probability_sum),
        "--sequence-distribution probabilities must sum to 100"
    );
    Ok(entries)
}

#[cfg(test)]
mod sequence_distribution_tests {
    use super::parse_sequence_distribution;

    #[test]
    fn probability_sum_uses_sampler_tolerance() {
        let accepted = parse_sequence_distribution("10,20:50;30,40:50.00005")
            .expect("sum inside the sampler tolerance");
        assert_eq!(accepted.len(), 2);

        let error = parse_sequence_distribution("10,20:50;30,40:50.001")
            .expect_err("sum outside the sampler tolerance");
        assert!(
            error
                .to_string()
                .contains("--sequence-distribution probabilities must sum to 100"),
            "{error}"
        );
    }
}

#[cfg(test)]
mod scenario_timing_tests {
    use aiperf_core::config::model::BenchmarkConfig;
    use aiperf_core::config::model::replay_engine::ReplayEngine;
    use aiperf_core::config::model::workload_kind::resolve_replay_engine;

    use super::apply_scenario_timing_mode;

    /// Config-time and runtime resolve the replay engine through one
    /// predicate over the planned phases. A scenario lock stamps only the
    /// phases it holds, so a kindless case-variant profiling name leaves an
    /// unset `dag_jsonl` run on the graph engine everywhere instead of
    /// validating as graph and then executing as trajectory. (A lone
    /// kindless `Profiling` phase is refused for want of a profiling phase,
    /// and one beside a recognised profiling phase by the scenario-lock
    /// validator, so neither runs.)
    #[test]
    fn scenario_lock_resolves_one_replay_engine_for_every_phase_name() {
        for (name, expected) in [
            ("profiling", ReplayEngine::Trajectory),
            ("Profiling", ReplayEngine::Graph),
        ] {
            let mut phase = crate::resolve::options::canonical_plan::default_phase();
            phase.common.name = name.to_owned();
            let mut phases = vec![phase];
            apply_scenario_timing_mode(&mut phases, Some("agentperf-v2"));
            let cfg = BenchmarkConfig {
                scenario: Some("agentperf-v2".to_owned()),
                datasets: Some(vec![
                    serde_json::from_value(serde_json::json!({
                        "type": "file", "path": "trace.jsonl", "format": "dag_jsonl",
                        "sampling": "sequential", "options": {}
                    }))
                    .unwrap(),
                ]),
                phases: Some(phases),
                ..BenchmarkConfig::default()
            };
            assert_eq!(resolve_replay_engine(&cfg), Ok(expected), "{name}");
        }
    }
}

pub fn parse_context_mode(value: &str) -> Result<ContextMode> {
    // Python's ConversationContextMode is a CaseInsensitiveStrEnum: `_missing_`
    // resolves through `_normalize_name` (lowercase, `-` -> `_`) before matching
    // the member values, as `parse_cache_bust` does below.
    match aiperf_core::registry::registry_id::normalize_ident(value).as_str() {
        "deltas_without_responses" => Ok(ContextMode::DeltasWithoutResponses),
        "deltas_with_responses" => Ok(ContextMode::DeltasWithResponses),
        "message_array_with_responses" => Ok(ContextMode::MessageArrayWithResponses),
        "message_array_without_responses" => Ok(ContextMode::MessageArrayWithoutResponses),
        _ => bail!("unsupported --context-mode {value:?}"),
    }
}

#[cfg(test)]
mod context_mode_tests {
    use super::*;

    #[test]
    fn context_mode_resolution_uses_oracle_identifier_normalization() {
        for (authored, expected) in [
            (
                "DELTAS_WITHOUT_RESPONSES",
                ContextMode::DeltasWithoutResponses,
            ),
            ("deltas-with-responses", ContextMode::DeltasWithResponses),
            (
                "MeSsAgE-ArRaY-With-Responses",
                ContextMode::MessageArrayWithResponses,
            ),
            (
                "MESSAGE_ARRAY_WITHOUT_RESPONSES",
                ContextMode::MessageArrayWithoutResponses,
            ),
        ] {
            assert_eq!(parse_context_mode(authored).unwrap(), expected);
        }
    }
}

pub fn parse_cache_bust(value: &str) -> Result<CacheBust> {
    // The oracle resolves through `_normalize_name` (lowercase, `-` -> `_`).
    let target = match aiperf_core::registry::registry_id::normalize_ident(value).as_str() {
        "none" => CacheBustTarget::None,
        "system_prefix" => CacheBustTarget::SystemPrefix,
        "system_suffix" => CacheBustTarget::SystemSuffix,
        "first_turn_prefix" => CacheBustTarget::FirstTurnPrefix,
        "first_turn_suffix" => CacheBustTarget::FirstTurnSuffix,
        "warmup_isolation_system" => CacheBustTarget::WarmupIsolationSystem,
        "warmup_isolation_first_turn" => CacheBustTarget::WarmupIsolationFirstTurn,
        _ => bail!("--cache-bust must name a supported cache-bust target"),
    };
    Ok(CacheBust {
        target,
        media_uuids: false,
    })
}

pub fn phase_concurrency(phase: &Phase) -> Option<u32> {
    match &phase.kind {
        PhaseKind::Concurrency { concurrency } => Some(*concurrency),
        PhaseKind::Poisson { concurrency, .. }
        | PhaseKind::Gamma { concurrency, .. }
                | PhaseKind::NeymanScott { concurrency, .. }
                | PhaseKind::BartlettLewis { concurrency, .. }
                | PhaseKind::Cox { concurrency, .. }
        | PhaseKind::Constant { concurrency, .. }
        // A stream-count override, not a request cap, but it is the phase's
        // concurrency and the CLI reports it the same way.
        | PhaseKind::SourcePaced { concurrency }
        | PhaseKind::UserCentric { concurrency, .. } => *concurrency,
        PhaseKind::FixedSchedule { .. } => None,
    }
}

/// Expand a leading `~` and reject symlinked path components for a CLI
/// file-read flag, returning the expanded path.
///
/// This is the fail-closed half of the oracle's `safe_read_template_path`:
/// the oracle converts a rejected read into an
/// error at the `system_prompt_file` and `rate_series` call sites, so these
/// seams must error rather than fall back. Expansion is deliberately applied
/// per field at the read seam — not inside the shared bounded readers — so
/// fields the oracle does not expand (e.g. the top-level `-f/--config` path)
/// keep their literal resolution.
fn expand_cli_read_path(path: &Path, label: &str) -> Result<PathBuf> {
    let expanded = match path.to_str() {
        Some(raw) => aiperf_core::fsio::path::expand_home_tilde(raw),
        None => path.to_path_buf(),
    };
    if let Some(component) = aiperf_core::fsio::path::first_symlink_component(&expanded) {
        bail!(
            "{label} {} has a symlinked path component: {}",
            expanded.display(),
            component.display()
        );
    }
    Ok(expanded)
}

/// Read the first non-whitespace trace line within the env-controlled decoded
/// header bound over a no-follow regular-file open. Gzip is magic-sniffed, not
/// suffix-selected. `Ok(None)` means EOF without a record; I/O, oversize and
/// UTF-8 failures remain errors. A partial gzip probe is not corpus validation.
pub fn read_first_trace_record(path: &std::path::Path) -> Result<Option<String>> {
    let limit = trace_header_limit(aiperf_core::env::read_raw(MAX_TRACE_HEADER_BYTES_ENV))?;
    read_trace_header(path, limit)
}

/// Read the first trace **data** record, skipping a leading `_format` header.
///
/// A trace file may open with a `_format` header record, which the loader
/// consumes as metadata instead of decoding as a data row. A probe that asks
/// what the file's rows look like — does the first row carry `timestamp`? —
/// must ask it of the first *data* record, or a headered trace is described by
/// a record that is not a row at all.
///
/// Same bound, no-follow open, gzip sniff and universal-newline framing as
/// [`read_first_trace_record`]; only the header record is skipped.
pub fn read_first_trace_data_record(path: &std::path::Path) -> Result<Option<String>> {
    let limit = trace_header_limit(aiperf_core::env::read_raw(MAX_TRACE_HEADER_BYTES_ENV))?;
    read_trace_header_skipping_consumed_header(path, limit, true)
}

/// Like [`read_first_trace_record`], but reads the stored bytes without gzip
/// magic-sniffing or decoding, from an already-open descriptor so the caller's
/// retained custody is preserved through the read.
///
/// Directory detection must agree with the engine's
/// `directory_starts_with_capture`, which reads a directory's first `.jsonl`
/// child raw, and with the oracle, which opens it as plain text. Decoding here
/// would let the plan gate accept a gzip-bodied `.jsonl` that neither the
/// engine nor the oracle can detect. Gzip bytes are not valid UTF-8, so they
/// surface as the same `Ok(None)`/error the raw path already produces.
///
/// `path` is used only for diagnostics. The caller is responsible for having
/// opened `file` no-follow against a retained parent handle.
pub fn read_first_trace_record_raw_from(
    path: &std::path::Path,
    file: std::fs::File,
) -> Result<Option<String>> {
    let limit = trace_header_limit(aiperf_core::env::read_raw(MAX_TRACE_HEADER_BYTES_ENV))?;
    read_trace_header_from(path, file, limit, false, false)
}

/// First record of local Parquet input for a plan-time probe.
///
/// The oracle's plan-time probes (`_probe_first_record`, `_read_first_parquet_record`,
/// `first_record_has_timestamp`) decode a Parquet first record through
/// `iter_records`; a text read cannot see one. Callers guard with
/// [`crate::dataset::loader::parquet::is_parquet_input`] so a non-Parquet path
/// keeps its existing text probe.
///
/// Every shard is opened through [`open_regular_file`], so a symlinked file or
/// shard is refused rather than followed: planning must not silently degrade to
/// "no timing" for a path ingestion would follow. An empty shard falls through
/// to the next one, matching the oracle's `first_record`.
///
/// A record the *generic* reader refuses is reported as absent, not as an
/// error: a schema-only loader (`baseten_trace`) projects its own columns and
/// must keep first refusal from the path, exactly as the engine's
/// `probe_parquet` does. Only the no-follow refusal and the lite-build feature
/// remedy propagate.
pub fn parquet_probe_record(path: &std::path::Path) -> Result<Option<serde_json::Value>> {
    parquet_probe_record_with(path, None)
}

/// [`parquet_probe_record`] restricted to `columns`.
///
/// Use this for a probe whose consumer reads only a fixed set of columns — the
/// fixed-schedule timing check reads `timestamp`/`delay`/`turns` — so the
/// Parquet reader never builds a column reader for the rest. A probe that feeds
/// structural detection must keep the full row ([`parquet_probe_record`]):
/// format detection inspects arbitrary columns, so dropping one can change which
/// loader claims the source.
pub fn parquet_probe_record_projected(
    path: &std::path::Path,
    columns: &[&str],
) -> Result<Option<serde_json::Value>> {
    parquet_probe_record_with(path, Some(columns))
}

fn parquet_probe_record_with(
    path: &std::path::Path,
    columns: Option<&[&str]>,
) -> Result<Option<serde_json::Value>> {
    let read_first = |shard: &std::path::Path, file: std::fs::File| match columns {
        Some(columns) => crate::dataset::loader::parquet::first_parquet_value_from_file_projected(
            shard, file, columns,
        ),
        None => crate::dataset::loader::parquet::first_parquet_value_from_file(shard, file),
    };
    if path.is_dir() {
        for shard in crate::dataset::loader::parquet::parquet_files(path)? {
            let file = open_regular_file(&shard, "dataset")?;
            if let Ok(Some(value)) = read_first(&shard, file) {
                return Ok(Some(value));
            }
        }
        return Ok(None);
    }
    let file = open_regular_file(path, "dataset")?;
    Ok(read_first(path, file).ok().flatten())
}

pub fn normalize_http_url(url: &str) -> String {
    if url.contains("://") {
        return url.to_owned();
    }
    let foreign_scheme = url.split_once(':').is_some_and(|(prefix, _)| {
        matches!(
            prefix.to_ascii_lowercase().as_str(),
            "data"
                | "file"
                | "ftp"
                | "ftps"
                | "gopher"
                | "javascript"
                | "ldap"
                | "ldaps"
                | "mailto"
                | "sftp"
                | "ssh"
                | "tel"
                | "vbscript"
                | "ws"
                | "wss"
        )
    });
    if foreign_scheme {
        url.to_owned()
    } else {
        format!("http://{url}")
    }
}

pub fn read_bounded_regular_file(path: &std::path::Path, description: &str) -> Result<String> {
    use aiperf_core::fsio::artifact_file::BoundedReadError;
    use aiperf_core::fsio::artifact_file::read_open_file_bounded;
    let file = open_regular_file(path, description)?;
    let limit = aiperf_core::protocol::execute::MAX_EXECUTE_REQUEST_BYTES;
    let bytes = read_open_file_bounded(file, limit as u64).map_err(|error| match error {
        BoundedReadError::TooLarge { .. } => anyhow::anyhow!(
            "{description} file {} exceeds the {limit} byte limit",
            path.display()
        ),
        BoundedReadError::SizeChanged => anyhow::anyhow!(
            "{description} file {} changed size while being read",
            path.display()
        ),
        BoundedReadError::Open(error)
        | BoundedReadError::Metadata(error)
        | BoundedReadError::Read(error) => {
            anyhow::Error::new(error).context(format!("read {description} file {}", path.display()))
        }
    })?;
    String::from_utf8(bytes)
        .with_context(|| format!("decode {description} file {} as UTF-8", path.display()))
}

pub fn open_regular_file(path: &std::path::Path, description: &str) -> Result<std::fs::File> {
    let metadata = std::fs::symlink_metadata(path)
        .with_context(|| format!("inspect {description} file {}", path.display()))?;
    ensure!(
        metadata.file_type().is_file(),
        "{description} path {} must be a regular file",
        path.display()
    );
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // `O_NONBLOCK` closes the pre-check-to-open window: a regular file
        // replaced by a FIFO after the `symlink_metadata` check would otherwise
        // block in `open` before the shared reader can refuse it. It is inert
        // for regular files, which is what the post-open check still requires.
        options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK);
    }
    let file = options
        .open(path)
        .with_context(|| format!("read {description} file {}", path.display()))?;
    ensure!(
        file.metadata()
            .with_context(|| format!("inspect opened {description} file {}", path.display()))?
            .file_type()
            .is_file(),
        "{description} path {} must be a regular file",
        path.display()
    );
    Ok(file)
}

/// Documentation for the bounded plan-time trace header probe.
///
/// @env type: u64
/// @env default: const
/// @env description: Decoded bytes examined before the first non-whitespace trace record during CLI planning (plain or magic-sniffed gzip). Defaults to 1 MiB; must be in 1..=u64::MAX-1. 0 is rejected, not an unbounded opt-out, to preserve the bounded planning probe. Unset or empty values use the default; non-Unicode, unparseable and out-of-range values hard-error naming the variable. No-follow regular-file checks remain in force; full gzip trailer validation occurs at dataset ingestion, not this partial header probe.
pub const MAX_TRACE_HEADER_BYTES_ENV: &str = "AIPERF_DATASET_MAX_TRACE_HEADER_BYTES";
const DEFAULT_MAX_TRACE_HEADER_BYTES: u64 = 1_048_576;

fn trace_header_limit(
    raw: std::result::Result<Option<String>, aiperf_core::env::EnvError>,
) -> Result<u64> {
    let Some(value) = raw?.filter(|value| !value.is_empty()) else {
        return Ok(DEFAULT_MAX_TRACE_HEADER_BYTES);
    };
    value
        .parse::<u64>()
        .ok()
        .filter(|limit| *limit > 0 && *limit < u64::MAX)
        .ok_or_else(|| {
            aiperf_core::env::EnvError::new(
                MAX_TRACE_HEADER_BYTES_ENV,
                "must be in 1..=u64::MAX-1 (0 does not disable the header bound)",
            )
            .into()
        })
}

fn read_trace_header(path: &std::path::Path, limit: u64) -> Result<Option<String>> {
    read_trace_header_skipping_consumed_header(path, limit, false)
}

/// [`read_trace_header`] with the leading `_format` header record skipped when
/// `skip_consumed_header` is set.
fn read_trace_header_skipping_consumed_header(
    path: &std::path::Path,
    limit: u64,
    skip_consumed_header: bool,
) -> Result<Option<String>> {
    let file = open_regular_file(path, "trace dataset")?;
    read_trace_header_from(path, file, limit, true, skip_consumed_header)
}

fn read_trace_header_from(
    path: &std::path::Path,
    file: std::fs::File,
    limit: u64,
    decode_gzip: bool,
    skip_consumed_header: bool,
) -> Result<Option<String>> {
    let mut source = BufReader::new(file);
    let is_gzip = decode_gzip && FrameEncoding::is_gzip(source.fill_buf()?);
    let source: Box<dyn Read> = if is_gzip {
        Box::new(crate::dataset::loader::file::GzipMembers::new(source))
    } else {
        Box::new(source)
    };
    let mut reader = BufReader::new(source.take(limit + 1));
    let mut total = 0_u64;
    let mut first_record_pending = true;
    loop {
        let mut bytes = Vec::new();
        let completed = loop {
            let available = reader
                .fill_buf()
                .with_context(|| format!("read trace dataset header {}", path.display()))?;
            if available.is_empty() {
                // EOF: a buffered final record without a trailing newline
                // still counts, exactly as the ingestion readers split.
                break !bytes.is_empty();
            }
            // Universal-newline framing: `\n`, `\r\n`, and a lone
            // `\r` each terminate one record, matching the oracle's text-mode
            // trace reads; without it, two CR-separated timestamped records
            // reach the timing probe as one malformed document.
            let boundary = available
                .iter()
                .position(|byte| *byte == b'\n' || *byte == b'\r');
            let Some(position) = boundary else {
                let take = available.len();
                bytes.extend_from_slice(available);
                total = total.saturating_add(take as u64);
                reader.consume(take);
                continue;
            };
            let take = position + 1;
            let carriage_return = available[position] == b'\r';
            bytes.extend_from_slice(&available[..take]);
            total = total.saturating_add(take as u64);
            reader.consume(take);
            if carriage_return {
                // A `\r` at the end of the buffered chunk can hide a
                // following `\n` in the next refill; consume it so `\r\n`
                // stays one boundary.
                if reader.fill_buf()?.first() == Some(&b'\n') {
                    bytes.push(b'\n');
                    total = total.saturating_add(1);
                    reader.consume(1);
                }
            }
            break true;
        };
        if !completed {
            return Ok(None);
        }
        if total > limit {
            return Err(aiperf_core::env::EnvError::new(
                MAX_TRACE_HEADER_BYTES_ENV,
                format!("trace dataset first record {} reached {total} decoded bytes, exceeding the configured {limit}; raise AIPERF_DATASET_MAX_TRACE_HEADER_BYTES", path.display()),
            ).into());
        }
        if !crate::dataset::loader::trim_jsonl_line(&bytes).is_empty() {
            // Only the file's first record can be the header, and it is
            // metadata rather than a row, so a data-record probe reads past it
            // exactly once. The byte bound above still covers everything
            // consumed.
            if first_record_pending {
                first_record_pending = false;
                if skip_consumed_header
                    && crate::dataset::loader::is_consumed_trace_format_header(
                        crate::dataset::loader::trim_jsonl_line(&bytes),
                    )
                {
                    continue;
                }
            }
            return String::from_utf8(bytes)
                .with_context(|| format!("decode trace dataset header {} as UTF-8", path.display()))
                .map(Some);
        }
    }
}

#[cfg(test)]
mod trace_header_gzip_tests {
    use std::io::Write;

    use super::*;

    fn gzip(bytes: &[u8]) -> Vec<u8> {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(bytes).unwrap();
        encoder.finish().unwrap()
    }

    #[test]
    fn header_limit_default_override_and_invalid() {
        assert_eq!(DEFAULT_MAX_TRACE_HEADER_BYTES, 1_048_576);
        assert_eq!(trace_header_limit(Ok(None)).unwrap(), 1_048_576);
        assert_eq!(
            trace_header_limit(Ok(Some(String::new()))).unwrap(),
            1_048_576
        );
        assert!(
            trace_header_limit(Err(aiperf_core::env::EnvError::new(
                MAX_TRACE_HEADER_BYTES_ENV,
                "non-Unicode"
            )))
            .unwrap_err()
            .to_string()
            .contains(MAX_TRACE_HEADER_BYTES_ENV)
        );
        assert_eq!(trace_header_limit(Ok(Some("17".into()))).unwrap(), 17);
        for value in [
            "0",
            "-1",
            "bad",
            "18446744073709551615",
            "18446744073709551616",
        ] {
            assert!(
                trace_header_limit(Ok(Some(value.into())))
                    .unwrap_err()
                    .to_string()
                    .contains(MAX_TRACE_HEADER_BYTES_ENV)
            );
        }
    }

    /// The data-record probe answers "what does the first row look like?" of
    /// the first row, not of the `_format` metadata record the loader consumes
    /// before any row.
    #[test]
    fn data_record_probe_skips_a_consumed_format_header() {
        let directory = tempfile::tempdir().unwrap();
        let header = "{\"_format\":{\"id\":\"mooncake_trace\",\"format_version\":1}}\n";
        let row = "{\"timestamp\":0}\n";

        let headered = directory.path().join("headered.jsonl");
        std::fs::write(&headered, format!("{header}{row}")).unwrap();
        assert_eq!(
            read_first_trace_data_record(&headered).unwrap().as_deref(),
            Some(row)
        );
        // The plain probe still reports the header: detection needs it.
        assert_eq!(
            read_first_trace_record(&headered).unwrap().as_deref(),
            Some(header)
        );

        // Gzip is decoded, then the header is skipped.
        let gz = directory.path().join("headered.jsonl.gz");
        std::fs::write(&gz, gzip(format!("{header}{row}").as_bytes())).unwrap();
        assert_eq!(
            read_first_trace_data_record(&gz).unwrap().as_deref(),
            Some(row)
        );

        // A header-only file has no data record.
        let header_only = directory.path().join("header-only.jsonl");
        std::fs::write(&header_only, header).unwrap();
        assert!(
            read_first_trace_data_record(&header_only)
                .unwrap()
                .is_none()
        );

        // A header naming a family that does not consume one is a row.
        let foreign = directory.path().join("foreign.jsonl");
        let foreign_header = "{\"_format\":{\"id\":\"bailian_trace\"}}\n";
        std::fs::write(&foreign, format!("{foreign_header}{row}")).unwrap();
        assert_eq!(
            read_first_trace_data_record(&foreign).unwrap().as_deref(),
            Some(foreign_header)
        );

        // Only the first record can be the header.
        let late = directory.path().join("late.jsonl");
        std::fs::write(&late, format!("{row}{header}{row}")).unwrap();
        assert_eq!(
            read_first_trace_data_record(&late).unwrap().as_deref(),
            Some(row)
        );
    }

    #[test]
    fn header_probe_accepts_long_gzip_filename_and_padding() {
        let directory = tempfile::tempdir().unwrap();
        let record = b"{\"timestamp\":0}\n";
        let mut bytes = gzip(record);
        bytes[3] |= 8;
        bytes.splice(
            10..10,
            std::iter::repeat_n(b'n', 70_000).chain(std::iter::once(0)),
        );
        bytes.extend_from_slice(&[0; 16]);
        let path = directory.path().join("long-name.gz");
        std::fs::write(&path, bytes).unwrap();
        assert_eq!(
            read_trace_header(&path, record.len() as u64)
                .unwrap()
                .unwrap()
                .as_bytes(),
            record
        );
    }

    #[test]
    fn header_probe_frames_lone_cr_like_the_oracle_text_read() {
        // The oracle's trace reads are universal-newlines text mode;
        // the bounded planning probe frames the same way, so two CR-separated
        // timestamped records yield the first record alone.
        let directory = tempfile::tempdir().unwrap();
        let first = b"{\"timestamp\":0}";
        let second = b"{\"timestamp\":1}";
        for (name, content, expected) in [
            (
                "cr.jsonl",
                [first.as_slice(), b"\r", second, b"\r"].concat(),
                [first.as_slice(), b"\r"].concat(),
            ),
            (
                "crlf.jsonl",
                [first.as_slice(), b"\r\n", second, b"\r\n"].concat(),
                [first.as_slice(), b"\r\n"].concat(),
            ),
            (
                "lf.jsonl",
                [first.as_slice(), b"\n", second, b"\n"].concat(),
                [first.as_slice(), b"\n"].concat(),
            ),
            (
                "cr_eof.jsonl",
                [first.as_slice(), b"\r"].concat(),
                [first.as_slice(), b"\r"].concat(),
            ),
            ("no_terminator.jsonl", first.to_vec(), first.to_vec()),
        ] {
            let path = directory.path().join(name);
            std::fs::write(&path, content).unwrap();
            assert_eq!(
                read_trace_header(&path, 1_048_576)
                    .unwrap()
                    .unwrap()
                    .as_bytes(),
                expected.as_slice(),
                "{name}"
            );
        }
        let path = directory.path().join("cr.jsonl.gz");
        std::fs::write(
            &path,
            gzip(&[first.as_slice(), b"\r", second, b"\r"].concat()),
        )
        .unwrap();
        assert_eq!(
            read_trace_header(&path, 1_048_576)
                .unwrap()
                .unwrap()
                .as_bytes(),
            [first.as_slice(), b"\r"].concat().as_slice()
        );
    }

    #[test]
    fn header_magic_suffix_members_empty_and_decoded_bound() {
        let directory = tempfile::tempdir().unwrap();
        let record = b"{\"timestamp\":0}\n";
        for (name, data) in [("plain.gz", record.to_vec()), ("magic.data", gzip(record))] {
            let path = directory.path().join(name);
            std::fs::write(&path, data).unwrap();
            assert_eq!(
                read_trace_header(&path, record.len() as u64)
                    .unwrap()
                    .unwrap()
                    .as_bytes(),
                record
            );
            assert!(
                read_trace_header(&path, record.len() as u64 - 1)
                    .unwrap_err()
                    .to_string()
                    .contains(MAX_TRACE_HEADER_BYTES_ENV)
            );
        }
        let path = directory.path().join("members");
        let mut data = gzip(b" \n");
        data.extend(gzip(record));
        std::fs::write(&path, data).unwrap();
        assert_eq!(
            read_trace_header(&path, record.len() as u64 + 2)
                .unwrap()
                .unwrap()
                .as_bytes(),
            record
        );
        std::fs::write(&path, gzip(b" \n")).unwrap();
        assert!(read_trace_header(&path, 2).unwrap().is_none());
        std::fs::write(&path, [0x1f, 0x8b]).unwrap();
        assert!(read_trace_header(&path, 2).is_err());
    }

    #[test]
    fn gzip_amplification_cannot_bypass_decoded_header_bound() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("large.gz");
        std::fs::write(&path, gzip(&vec![b' '; 4096])).unwrap();
        assert!(
            read_trace_header(&path, 32)
                .unwrap_err()
                .to_string()
                .contains("33 decoded bytes")
        );
    }

    #[cfg(unix)]
    #[test]
    fn gzip_probe_preserves_no_follow_and_regular_file_guards() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("input.gz");
        std::fs::write(&path, gzip(b"{}\n")).unwrap();
        let link = directory.path().join("link.gz");
        std::os::unix::fs::symlink(&path, &link).unwrap();
        assert!(read_trace_header(&link, 32).is_err());
        assert!(read_trace_header(directory.path(), 32).is_err());
    }
}

#[cfg(test)]
mod parquet_probe_tests {
    use std::sync::Arc;

    use parquet::data_type::{ByteArray, ByteArrayType, Int64Type};
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;

    use super::*;

    /// One row of `(text, timestamp)`; `timestamp` is omitted from the schema
    /// when `with_timestamp` is false.
    fn write_parquet(path: &std::path::Path, with_timestamp: bool) {
        let message = if with_timestamp {
            "message schema { REQUIRED BYTE_ARRAY text (UTF8); REQUIRED INT64 timestamp; }"
        } else {
            "message schema { REQUIRED BYTE_ARRAY text (UTF8); }"
        };
        let schema = Arc::new(parse_message_type(message).unwrap());
        let mut bytes = Vec::new();
        {
            let mut writer =
                SerializedFileWriter::new(&mut bytes, schema, Default::default()).unwrap();
            let mut group = writer.next_row_group().unwrap();
            let mut text = group.next_column().unwrap().unwrap();
            text.typed::<ByteArrayType>()
                .write_batch(&[ByteArray::from(b"hello".to_vec())], None, None)
                .unwrap();
            text.close().unwrap();
            if with_timestamp {
                let mut timestamp = group.next_column().unwrap().unwrap();
                timestamp
                    .typed::<Int64Type>()
                    .write_batch(&[1_000], None, None)
                    .unwrap();
                timestamp.close().unwrap();
            }
            group.close().unwrap();
            writer.close().unwrap();
        }
        std::fs::write(path, &bytes).unwrap();
    }

    #[test]
    fn reads_the_first_record_of_a_parquet_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.parquet");
        write_parquet(&path, true);

        let record = parquet_probe_record(&path).unwrap().expect("record");
        assert_eq!(record["text"], "hello");
        assert_eq!(record["timestamp"], 1_000);
    }

    #[test]
    fn reads_a_projected_first_record_of_a_parquet_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.parquet");
        write_parquet(&path, true);

        let record = parquet_probe_record_projected(&path, &["timestamp"])
            .unwrap()
            .expect("record");
        assert_eq!(record["timestamp"], 1_000);
        assert!(record.get("text").is_none());
    }

    #[test]
    fn reads_the_first_record_of_a_parquet_directory() {
        let directory = tempfile::tempdir().unwrap();
        write_parquet(&directory.path().join("train-00000-of-00001.parquet"), true);

        let record = parquet_probe_record(directory.path())
            .unwrap()
            .expect("record");
        assert_eq!(record["text"], "hello");
    }

    /// A symlinked input is refused, not silently reported as "no record": the
    /// planning probe must not degrade to absent timing for a path ingestion
    /// would follow. Repository policy requires no-follow at every path boundary.
    #[cfg(unix)]
    #[test]
    fn refuses_a_symlinked_parquet_file() {
        let directory = tempfile::tempdir().unwrap();
        let real = directory.path().join("real.parquet");
        write_parquet(&real, true);
        let link = directory.path().join("link.parquet");
        std::os::unix::fs::symlink(&real, &link).unwrap();

        let error = parquet_probe_record(&link).unwrap_err();
        assert!(
            error.to_string().contains("must be a regular file"),
            "{error}"
        );
    }

    /// The shard branch opens each shard through the same no-follow check, so a
    /// symlinked shard is refused rather than followed.
    #[cfg(unix)]
    #[test]
    fn refuses_a_symlinked_shard_in_a_parquet_directory() {
        let directory = tempfile::tempdir().unwrap();
        let real = directory.path().join("real.parquet");
        write_parquet(&real, true);
        std::os::unix::fs::symlink(&real, directory.path().join("train-00000-of-00001.parquet"))
            .unwrap();

        let error = parquet_probe_record(directory.path()).unwrap_err();
        assert!(
            error.to_string().contains("must be a regular file"),
            "{error}"
        );
    }
}
