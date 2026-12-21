// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Metrics canonical option declarations.
//!
//! One `canonical_options!` block declares every mechanical surface of each
//! `benchmark.metrics` option — the private Clap field, the closed Config-v2
//! decoder field, the typed `MetricsOverlay` constructor, the descriptor
//! inventory entry, and the common-harness descriptor test cases. The
//! `decode_surface;` header additionally registers the generated YAML
//! fragment into the Config-v2 decode-surface registry, so the
//! option-surface parity gate's decode-tree walk sees the canonical keys
//! (including the one-level nested `steadyState` section, whose generated
//! `CanonicalMetricsSteadyStateYaml` fragment is registered the same way).
//! Every `benchmark.metrics` key is canonical, so the generated fragment
//! replaces the hand-written `ConfigMetrics` as a plain nested field on
//! `ConfigBenchmark` — no two-stage capture.
//!
//! The metrics overlay variants carry plain payloads, not
//! `AuthoredValue<T>`: `crate::resolve::options::config::env` constructs `MetricsOverlay`
//! directly for the hand-owned `AIPERF_METRICS_*` env surfaces, so this
//! owner registers `yaml_apply_authored: false` and
//! `cli_overlay_authored: false` in the macro's owner table. Defaults,
//! validation bodies, and materialization stay as the handwritten named
//! functions below.

use aiperf_core::canonical_options;

canonical_options! {
    owner = metrics;
    options_root = crate::resolve::options;
    decode_surface = crate::resolve::options::option_surface;
    generated_cases(module = crate::resolve::options::generated_cases, feature = "test-util");
    fallible_overlays;

    /// Bounded-memory sketch retention for per-record metrics (wire
    /// `Metrics.sketch`, present only when enabled). Spelled identically on
    /// both surfaces' canonical forms; the CLI flag is a valueless switch.
    #[option(
        cli(
            long = "sketch-metrics",
            help = "Enable bounded-memory sketch retention for per-record metrics",
            heading = "Telemetry",
            shape = "switch"
        ),
        yaml(canonical = "sketch"),
        absence = default(default_sketch),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
    )]
    sketch: Option<bool>;

    /// Percentage difference between client-tokenized and endpoint-reported
    /// token counts above which a request is counted as discrepant (contract
    /// `Metrics.usage_diff_threshold_pct`). Absent selects the native default
    /// (10).
    #[option(
        env(var = "AIPERF_METRICS_USAGE_PCT_DIFF_THRESHOLD", type_hint = "f64 (finite, 0..=100)", apply = crate::resolve::options::config::env::apply_usage_diff_threshold),
        cli(long = "usage-diff-threshold-pct", help = "Warn when client and server token counts differ by more than this percentage (0..100)", heading = "Telemetry", validate = validate_cli_usage_diff_threshold_pct),
        yaml(canonical = "usageDiffThresholdPct"),
        absence = default(default_usage_diff_threshold_pct),
        validate = validate_usage_diff_threshold_pct,
        auto = forbidden,
        samples(
            cli_valid = ["15", "0", "100"],
            cli_invalid = ["150", "-1", "NaN"],
            yaml_valid = ["15", "0", "100"],
            yaml_invalid = ["150", "-1"],
        ),
    )]
    usage_diff_threshold_pct: Option<f64>;

    /// Percentage by which actual output length may fall short of the
    /// requested length before the request counts as mismatched (contract
    /// `Metrics.osl_mismatch_threshold_pct`). Absent selects the native
    /// default (5).
    #[option(
        env(var = "AIPERF_METRICS_OSL_MISMATCH_PCT_THRESHOLD", type_hint = "f64 (finite, 0..=100)", apply = crate::resolve::options::config::env::apply_osl_mismatch_threshold),
        cli(long = "osl-mismatch-threshold-pct", help = "Output-length mismatch percentage allowance (0..100), capped by --osl-mismatch-max-tokens", heading = "Telemetry", validate = validate_cli_osl_mismatch_threshold_pct),
        yaml(canonical = "oslMismatchThresholdPct"),
        absence = default(default_osl_mismatch_threshold_pct),
        validate = validate_osl_mismatch_threshold_pct,
        auto = forbidden,
        samples(
            cli_valid = ["5", "0", "100"],
            cli_invalid = ["150", "-1", "NaN"],
            yaml_valid = ["5", "0", "100"],
            yaml_invalid = ["150", "-1"],
        ),
    )]
    osl_mismatch_threshold_pct: Option<f64>;

    /// Absolute cap, in tokens, on the OSL-mismatch allowance (contract
    /// `Metrics.osl_mismatch_max_tokens`). Absent selects the native default
    /// (50).
    #[option(
        env(var = "AIPERF_METRICS_OSL_MISMATCH_MAX_TOKEN_THRESHOLD", type_hint = "f64 (finite, >= 1; integer lexemes saturate above u64::MAX)", apply = crate::resolve::options::config::env::apply_osl_mismatch_max_tokens),
        cli(long = "osl-mismatch-max-tokens", help = "Absolute cap on the output-length mismatch allowance (at least 1 token)", heading = "Telemetry", validate = validate_cli_osl_mismatch_max_tokens),
        yaml(canonical = "oslMismatchMaxTokens"),
        absence = default(default_osl_mismatch_max_tokens),
        validate = validate_osl_mismatch_max_tokens,
        auto = forbidden,
        samples(
            cli_valid = ["50", "1"],
            cli_invalid = ["0", "-5", "NaN"],
            yaml_valid = ["50", "1"],
            yaml_invalid = ["0", "-5"],
        ),
    )]
    osl_mismatch_max_tokens: Option<f64>;

    /// Closed-loop steady-state windowing for concurrency-target runs (wire
    /// `Metrics.steady_state.enabled`): when enabled and a concurrency target
    /// is configured, the metrics plane emits a steady-state summary over the
    /// auto-detected saturated window. The CLI flag is a valueless switch;
    /// the YAML key nests one section deep under `steadyState`.
    #[option(
        cli(
            long = "steady-state",
            help = "Enable closed-loop steady-state windowing for concurrency-target runs",
            heading = "Telemetry",
            shape = "switch"
        ),
        yaml(canonical = "steadyState.enabled"),
        absence = grouped(steady_state_section_default),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
    )]
    steady_state_enabled: bool;

    /// Occupancy fraction of the concurrency target that defines "steady"
    /// (wire `Metrics.steady_state.fraction`). Must be in `(0, 1]`; absent
    /// selects the native default (0.8).
    #[option(
        yaml(canonical = "steadyState.fraction"),
        absence = grouped(steady_state_section_default),
        validate = validate_steady_state_fraction,
        auto = forbidden,
        samples(
            yaml_valid = ["0.9", "1"],
            yaml_invalid = ["bogus", "0", "-0.5", "1.5"],
        ),
    )]
    steady_state_fraction: Option<f64>;

    /// Hybrid latency mode (wire `Metrics.steady_state.hybrid_latency`):
    /// latency and percentile metrics come from the whole profiling phase and
    /// only throughput from the steady window. The wire model omits `false`
    /// (`skip_serializing_if`), so the only YAML sample that projects to the
    /// serialized run is `true`.
    #[option(
        yaml(canonical = "steadyState.hybridLatency"),
        absence = grouped(steady_state_section_default),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true"],
            yaml_invalid = ["bogus"],
        ),
    )]
    hybrid_latency: bool;

    /// Metrics time-slicing window in seconds (wire
    /// `Metrics.slice_duration_seconds`): the CLI half of the registry's
    /// `benchmark.artifacts.slice_duration` row. The YAML half
    /// (`benchmark.artifacts.slice_duration` / `sliceDuration`) is the
    /// artifacts owner's operation leaf — a `ConfigDuration` union with a
    /// hand-owned positivity rule — landing on the same typed field; the two
    /// surfaces deliberately stay unmerged, and this CLI overlay applies
    /// after the config base so it still overrides an authored YAML value.
    /// The declared finite domain keeps the hand-written sweep's verbatim
    /// message; `crate::resolve::config::normalize` reads the generated
    /// fragment field (`slice_duration`, long-derived from `--slice-duration`)
    /// and delegates here.
    /// Absent leaves the wire field null (metrics time slicing disabled).
    ///
    /// The leaf declares `wire = derived` (permitted outright for a CLI-only
    /// leaf): its declared type is the plain scalar `f64` matching the
    /// overlay variant's payload, and a plain-scalar declaration's generated
    /// omission assertion compares the wire `Value` against the bare default
    /// directly (no `serde_json::to_value`), which cannot express the
    /// absent-to-null semantics (`Null != Option<f64>`). The wire projection
    /// stays pinned by the hand tests:
    /// `crate::resolve::options::profile::tests::native_profile_cli_sets_slice_duration_seconds`
    /// and the artifacts owner's slice-duration routing test.
    #[option(
        cli(long = "slice-duration", help = "Divide the benchmark timeline into fixed-length windows of this many seconds and compute metrics per window", heading = "Telemetry"),
        wire = derived,
        absence = default(default_slice_duration_seconds),
        validate = validate_slice_duration_seconds,
        auto = forbidden,
        samples(cli_valid = ["30"], cli_invalid = ["abc", "inf"]),
    )]
    slice_duration_seconds: f64;

    /// Goodput SLOs (wire `run.cfg.metrics.slos` through the `Slos`
    /// operation). A CLI-only parsing-contract option: `goodput_cli_overlays`
    /// parses the space-separated `KEY:VALUE` pairs. Declared last so the
    /// SLOs fold after the other metrics overlays.
    #[option(
        cli(
            long = "goodput",
            help = "Service-level objectives for goodput as space-separated KEY:VALUE pairs (metric tag and threshold in the metric's display unit)",
            heading = "Load",
            num_args = 1..,
            construct = goodput_cli_overlays,
        ),
        path = "benchmark.metrics.slos",
        wire = derived,
        absence = default(default_cli_goodput),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(cli_valid = ["request_latency:100"], cli_invalid = ["nopair"]),
    )]
    goodput: Vec<String>;
}

/// Canonical default owner for bounded-memory sketch retention: absent (the
/// wire field is present only when enabled). Must equal the resolved model's
/// serde default for `sketch` (the derived `Option` default, cross-referenced
/// on the field in `aiperf_core::config::model::metrics`).
pub(crate) fn default_sketch() -> Option<bool> {
    None
}

/// Canonical default owner for the usage token-count difference threshold:
/// absent, so the native default (10) applies. Must equal the resolved
/// model's serde default for `usage_diff_threshold_pct` (the derived `Option`
/// default, cross-referenced on the field in
/// `aiperf_core::config::model::metrics`).
pub(crate) fn default_usage_diff_threshold_pct() -> Option<f64> {
    None
}

/// Canonical default owner for the OSL-mismatch percentage threshold: absent,
/// so the native default (5) applies. Must equal the resolved model's serde
/// default for `osl_mismatch_threshold_pct` (the derived `Option` default,
/// cross-referenced on the field in `aiperf_core::config::model::metrics`).
pub(crate) fn default_osl_mismatch_threshold_pct() -> Option<f64> {
    None
}

/// Canonical default owner for the OSL-mismatch token cap: absent, so the
/// native default (50) applies. Must equal the resolved model's serde default
/// for `osl_mismatch_max_tokens` (the derived `Option` default,
/// cross-referenced on the field in `aiperf_core::config::model::metrics`).
pub(crate) fn default_osl_mismatch_max_tokens() -> Option<f64> {
    None
}

/// Canonical default owner for the metrics time-slicing window: absent, so
/// time slicing stays disabled. Must equal the resolved model's serde
/// default for `slice_duration_seconds` (the derived `Option` default,
/// cross-referenced on the field in `aiperf_core::config::model::metrics`).
pub(crate) fn default_slice_duration_seconds() -> Option<f64> {
    None
}

/// Grouped cross-field policy for the `steadyState` section: a present
/// section materializes this default before any authored leaf applies, so
/// `steadyState: {}` authors the section default (the hand-written
/// `ConfigSteadyState` decoder's serde defaults: `enabled: false`,
/// `fraction: None`, `hybrid_latency: false`). Must equal the resolved
/// model's `Default` (`aiperf_core::config::model::metrics`, derived). The
/// generated YAML apply materializes it through `SteadyState::default()`, and
/// the `--steady-state` CLI operation consumes this function by name so the
/// CLI-side section default cannot drift from the declared policy.
pub(crate) fn steady_state_section_default() -> aiperf_core::config::model::metrics::SteadyState {
    aiperf_core::config::model::metrics::SteadyState::default()
}

/// Shared canonical validator for options whose authored grammar carries no
/// constraint beyond each surface's own type decode: every value of the
/// declared type is accepted as authored.
fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
    Ok(())
}

/// The percentage-threshold rule shared by both metrics thresholds: finite
/// and within 0..=100. `key` is the canonical YAML key the failure names
/// (matching the hand-written `into_metrics` messages verbatim).
fn validate_threshold_pct(value: &Option<f64>, key: &str) -> anyhow::Result<()> {
    if let Some(percent) = value {
        anyhow::ensure!(
            percent.is_finite() && (0.0..=100.0).contains(percent),
            "benchmark.metrics.{key} must be a finite number from 0 to 100"
        );
    }
    Ok(())
}

// CLI validation uses the same constraints, but names the authored flag so
// remediation does not require translating a Config-v2 diagnostic.
fn validate_cli_usage_diff_threshold_pct(value: &Option<f64>) -> anyhow::Result<()> {
    validate_usage_diff_threshold_pct(value)
        .map_err(|error| anyhow::anyhow!("--usage-diff-threshold-pct: {error}"))
}

fn validate_cli_osl_mismatch_threshold_pct(value: &Option<f64>) -> anyhow::Result<()> {
    validate_osl_mismatch_threshold_pct(value)
        .map_err(|error| anyhow::anyhow!("--osl-mismatch-threshold-pct: {error}"))
}

fn validate_cli_osl_mismatch_max_tokens(value: &Option<f64>) -> anyhow::Result<()> {
    validate_osl_mismatch_max_tokens(value)
        .map_err(|error| anyhow::anyhow!("--osl-mismatch-max-tokens: {error}"))
}

/// Canonical validator for the usage token-count difference threshold: a
/// finite percentage from 0 to 100.
fn validate_usage_diff_threshold_pct(value: &Option<f64>) -> anyhow::Result<()> {
    validate_threshold_pct(value, "usageDiffThresholdPct")
}

/// Canonical validator for the OSL-mismatch percentage threshold: a finite
/// percentage from 0 to 100.
fn validate_osl_mismatch_threshold_pct(value: &Option<f64>) -> anyhow::Result<()> {
    validate_threshold_pct(value, "oslMismatchThresholdPct")
}

/// Canonical validator for the OSL-mismatch token cap: finite and at least 1.
fn validate_osl_mismatch_max_tokens(value: &Option<f64>) -> anyhow::Result<()> {
    if let Some(tokens) = value {
        anyhow::ensure!(
            tokens.is_finite() && *tokens >= 1.0,
            "benchmark.metrics.oslMismatchMaxTokens must be a finite number >= 1"
        );
    }
    Ok(())
}

/// Canonical validator for the steady-state occupancy fraction: a finite
/// fraction in `(0, 1]` when authored. The accepted interval is
/// owned by `is_valid_steady_state_fraction`. Unlike the
/// sibling threshold validators, the refusal echoes the resolved value: this
/// validator is the one that fires on the config-file path, and a templated or
/// env-substituted fraction is only identifiable from the resolved number.
fn validate_steady_state_fraction(value: &Option<f64>) -> anyhow::Result<()> {
    if let Some(fraction) = value {
        anyhow::ensure!(
            aiperf_core::model::metrics::is_valid_steady_state_fraction(*fraction),
            "benchmark.metrics.steadyState.fraction must be a finite number in (0, 1]; got {fraction}"
        );
    }
    Ok(())
}

/// Per-option domain of the metrics time-slicing window, shared by
/// declaration validation and the ordered validation pass. A non-finite
/// window would serialize as null on the protocol-v2 wire, silently disabling
/// metrics slicing.
pub fn validate_slice_duration_seconds(value: &f64) -> anyhow::Result<()> {
    anyhow::ensure!(
        value.is_finite(),
        "--slice-duration must be finite; native runs do not support infinite durations, use a large finite value"
    );
    Ok(())
}

/// `--goodput` constructor: the parsed SLO map.
fn goodput_cli_overlays(
    args: &CanonicalMetricsArgs,
) -> anyhow::Result<Vec<crate::resolve::options::canonical_plan::CanonicalOverlay>> {
    Ok(vec![
        crate::resolve::options::canonical_plan::CanonicalOverlay::MetricsField(
            crate::resolve::options::canonical_plan::MetricsOverlay::Slos(
                crate::resolve::options::config::values::parse_goodput_slos(&args.goodput)?,
            ),
        ),
    ])
}

/// Canonical default owner for `--goodput`: no SLOs. Referenced only by the
/// generated omission test.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_cli_goodput() -> Vec<String> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The guarded CLI YAML pre-parse rejects non-finite scalars with a
    /// key-less "Config-v2 numbers must be finite" error before the canonical
    /// validator runs, so a non-finite value cannot serve as an end-to-end
    /// `yaml_invalid` sample (the generated test asserts the message names
    /// the canonical key). Pin the validators' `is_finite` arms here instead,
    /// together with the range arms: the threshold and token-cap messages are
    /// the ones the hand-written `into_metrics` reported verbatim, while the
    /// steady-state refusal adds the accepted interval and the echoed resolved
    /// value.
    #[test]
    fn metrics_validators_keep_the_into_metrics_messages() {
        for value in [Some(150.0), Some(-1.0), Some(f64::NAN), Some(f64::INFINITY)] {
            let message = format!(
                "{:#}",
                validate_usage_diff_threshold_pct(&value)
                    .expect_err("an out-of-range or non-finite threshold must be rejected")
            );
            assert_eq!(
                message,
                "benchmark.metrics.usageDiffThresholdPct must be a finite number from 0 to 100"
            );
            let message = format!(
                "{:#}",
                validate_osl_mismatch_threshold_pct(&value)
                    .expect_err("an out-of-range or non-finite threshold must be rejected")
            );
            assert_eq!(
                message,
                "benchmark.metrics.oslMismatchThresholdPct must be a finite number from 0 to 100"
            );
        }
        for value in [Some(0.0), Some(-5.0), Some(f64::NAN)] {
            let message = format!(
                "{:#}",
                validate_osl_mismatch_max_tokens(&value)
                    .expect_err("a sub-token or non-finite cap must be rejected")
            );
            assert_eq!(
                message,
                "benchmark.metrics.oslMismatchMaxTokens must be a finite number >= 1"
            );
        }
        for value in [
            Some(f64::NAN),
            Some(f64::NEG_INFINITY),
            Some(f64::INFINITY),
            Some(0.0),
            Some(-0.5),
            Some(1.5),
            Some(1.0000001),
        ] {
            let message = format!(
                "{:#}",
                validate_steady_state_fraction(&value)
                    .expect_err("a non-finite or out-of-range fraction must be rejected")
            );
            let fraction = value.expect("the loop authors only Some values");
            assert_eq!(
                message,
                format!(
                    "benchmark.metrics.steadyState.fraction must be a finite number in (0, 1]; got {fraction}"
                )
            );
        }
        // In-range and absent values are accepted as authored.
        for value in [Some(0.0), Some(100.0), None] {
            validate_usage_diff_threshold_pct(&value).expect("an in-range threshold is accepted");
            validate_osl_mismatch_threshold_pct(&value).expect("an in-range threshold is accepted");
        }
        validate_osl_mismatch_max_tokens(&Some(1.0)).expect("the minimum cap is accepted");
        for value in [Some(0.1), Some(0.8), Some(1.0), None] {
            validate_steady_state_fraction(&value).expect("an in-range fraction is accepted");
        }
    }

    /// The hand-written `into_metrics` validated `usageDiffThresholdPct`,
    /// `oslMismatchThresholdPct`, `oslMismatchMaxTokens`, and
    /// `steadyState.fraction` in that order, reporting the first failure. The
    /// generated apply runs in declaration order, which preserves that
    /// relative order; pin it so a declaration reorder cannot silently change
    /// which error a multiply-invalid document reports.
    #[test]
    fn first_validation_error_order_matches_into_metrics() {
        let fragment = CanonicalMetricsYaml {
            usage_diff_threshold_pct: Some(Some(150.0)),
            osl_mismatch_threshold_pct: Some(Some(-1.0)),
            osl_mismatch_max_tokens: Some(Some(0.0)),
            steady_state: Some(CanonicalMetricsSteadyStateYaml {
                fraction: Some(Some(f64::NAN)),
                ..CanonicalMetricsSteadyStateYaml::default()
            }),
            ..CanonicalMetricsYaml::default()
        };
        let mut metrics = crate::resolve::options::canonical_plan::Metrics::default();
        let message = format!(
            "{:#}",
            fragment
                .apply(&mut metrics)
                .expect_err("the first invalid field must fail the apply")
        );
        assert!(
            message.contains("usageDiffThresholdPct"),
            "the first failure must be the usage threshold: {message}"
        );

        let fragment = CanonicalMetricsYaml {
            osl_mismatch_max_tokens: Some(Some(0.0)),
            steady_state: Some(CanonicalMetricsSteadyStateYaml {
                fraction: Some(Some(f64::NAN)),
                ..CanonicalMetricsSteadyStateYaml::default()
            }),
            ..CanonicalMetricsYaml::default()
        };
        let mut metrics = crate::resolve::options::canonical_plan::Metrics::default();
        let message = format!(
            "{:#}",
            fragment
                .apply(&mut metrics)
                .expect_err("the first invalid field must fail the apply")
        );
        assert!(
            message.contains("oslMismatchMaxTokens"),
            "the token cap fails before the fraction: {message}"
        );
    }
}
