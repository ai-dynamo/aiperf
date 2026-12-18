// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Otel canonical option declarations.
//!
//! One `canonical_options!` block declares every mechanical YAML surface of
//! each canonical `benchmark.otel` key — the closed Config-v2 decoder
//! fragment, the descriptor inventory entry, and the common-harness
//! descriptor test cases. The `decode_surface;` header registers the
//! generated fragment into the Config-v2 decode-surface registry so the
//! option-surface parity gate's decode-tree walk sees the canonical keys.
//! The section also carries the hand-owned open `resourceAttributes` bag,
//! so `benchmark.otel` routes through the two-stage `ConfigOtelCapture`
//! decode in `crate::resolve::options::profile`, mirroring the endpoint owner.
//!
//! The required `metricsUrl` key names the wire
//! `OtelExport.endpoint` field and its CLI flag (`--otel-url`) disagrees
//! with the YAML key spelling. The declarations follow the resolved wire
//! field names (the generated apply assigns them and the generated wire
//! assertions navigate by them), so the endpoint leaf declares `endpoint`
//! with canonical key `metricsUrl`, and `genAiProvider` declares
//! `provider`. The required-presence gate lives in the capture decode so
//! the failure keeps the hand-written decoder's exact `missing field`
//! message; `absence = required` records the policy on the descriptor.
//!
//! The `stream*` pair is a second naming exception: one `--stream` flag
//! feeds the two wire bools `stream_metrics_enabled` and
//! `stream_timing_enabled`. Each YAML key is an ordinary canonical leaf
//! whose generated apply arm onto the default-`true` sink field reproduces
//! the hand `unwrap_or(true)` fold; the flag is a fold-constructor surface
//! on `stream_metrics_enabled` authoring a `Vec<String>` domain list, with
//! the hand-written validator keeping the verbatim `--stream values must
//! be default, metrics, timing, or none` rejection and the constructor
//! resolving the domains to the two `OtelOverlay` bools (`none` clears
//! both, `default` authors both, `metrics`/`timing` author their own).
//!
//! `benchmark.otel` CLI flags use the canonical surface, except for the
//! hand-owned `--otel-resource-attributes`. `--otel-url` anchors the grouped
//! policy: generated `enforce_group_policies` covers canonical members,
//! including `--stream`, while the resource-attributes gate is hand-written.
//! Both emit `--otel options require --otel-url`. Accept-any leaves have empty
//! `cli_invalid` samples; the URL samples cover a standalone empty string,
//! which is accepted and stored verbatim.

use aiperf_core::canonical_options;

canonical_options! {
    owner = otel;
    options_root = crate::resolve::options;
    decode_surface = crate::resolve::options::option_surface;
    generated_cases(module = crate::resolve::options::generated_cases, feature = "test-util");
    fallible_overlays;
    group(anchor = endpoint, presence = ("--otel options require --otel-url", "missing field `metricsUrl`"));

    /// OTLP metrics endpoint (wire `OtelExport.endpoint`, authored as
    /// `benchmark.otel.metricsUrl`; the native exporter appends
    /// `/v1/metrics`). Required when the section is present — the
    /// required-presence failure is enforced by the section capture so it
    /// keeps the hand-written decoder's exact `missing field` message.
    #[option(
        cli(
            long = "otel-url",
            help = "OTLP metrics endpoint URL (the exporter appends /v1/metrics)",
            heading = "Telemetry",
        ),
        yaml(canonical = "metricsUrl"),
        absence = required,
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            cli_valid = ["http://localhost:4319", ""],
            cli_invalid = [],
            yaml_valid = ["http://localhost:4317", "http://collector:4318/v1/metrics"],
            yaml_invalid = ["42"],
        ),
    )]
    endpoint: String;

    /// GenAI provider label attached to OTLP records (wire
    /// `OtelExport.provider`, authored as `genAiProvider`). Absent omits the
    /// label.
    #[option(
        cli(
            long = "gen-ai-provider",
            help = "GenAI provider label attached to OTLP records",
            heading = "Telemetry",
        ),
        yaml(canonical = "genAiProvider"),
        absence = default(default_provider),
        validate = accept_any_authored_value,
        auto = literal,
        samples(
            cli_valid = ["openai"],
            cli_invalid = [],
            yaml_valid = ["nvidia", "openai"],
            yaml_invalid = ["42"],
        ),
    )]
    provider: Option<String>;

    /// Bounded native OTLP queue capacity (wire
    /// `OtelExport.buffer_capacity`). Absent selects the exporter default.
    #[option(
        cli(
            long = "otel-buffer-capacity",
            help = "Bounded native OTLP queue capacity",
            heading = "Telemetry",
        ),
        yaml(canonical = "bufferCapacity"),
        absence = default(default_buffer_capacity),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            cli_valid = ["8192"],
            cli_invalid = ["bogus"],
            yaml_valid = ["4096", "0"],
            yaml_invalid = ["-1", "bogus"],
        ),
    )]
    buffer_capacity: Option<usize>;

    /// Maximum records per native OTLP export batch (wire
    /// `OtelExport.max_batch_records`). Absent selects the exporter default.
    #[option(
        cli(
            long = "otel-max-batch-records",
            help = "Maximum records per native OTLP export batch",
            heading = "Telemetry",
        ),
        yaml(canonical = "maxBatchRecords"),
        absence = default(default_max_batch_records),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            cli_valid = ["1024"],
            cli_invalid = ["bogus"],
            yaml_valid = ["512", "1"],
            yaml_invalid = ["-1", "bogus"],
        ),
    )]
    max_batch_records: Option<usize>;

    /// Maximum interval between native OTLP exports, in seconds (wire
    /// `OtelExport.flush_interval_seconds`). Absent selects the exporter
    /// default.
    #[option(
        cli(
            long = "otel-flush-interval-seconds",
            help = "Maximum interval between native OTLP exports, in seconds",
            heading = "Telemetry",
        ),
        yaml(canonical = "flushIntervalSeconds"),
        absence = default(default_flush_interval_seconds),
        validate = validate_flush_interval_seconds,
        auto = forbidden,
        samples(
            cli_valid = ["1.5"],
            cli_invalid = ["bogus", "inf"],
            yaml_valid = ["2.5", "0"],
            yaml_invalid = ["bogus"],
        ),
    )]
    flush_interval_seconds: Option<f64>;

    /// Whether terminal request metric records stream to the live OTLP sink
    /// (wire `OtelExport.stream_metrics_enabled`). The `--stream` flag is a
    /// fold-constructor surface on this leaf: one flag feeds both stream
    /// domains, so the CLI fragment field is the authored
    /// domain list (`Vec<String>`, `num_args = 1..`) and the hand-written
    /// `otel_stream_cli_overlays` constructor projects the resolved pair.
    /// The CLI-involving generated tests assert compile-success only; the
    /// wire projection is pinned by the hand tests below and in
    /// `crate::resolve::options::profile`. The omission body keeps the section present (the
    /// required `metricsUrl` baseline) so the absent leaf materializes the
    /// declared default on the wire.
    #[option(
        cli(
            long = "stream",
            help = "Stream terminal request metric records to the live OTLP sink",
            heading = "Telemetry",
            num_args = 1..,
            field = Vec<String>,
            validate = validate_otel_stream_cli,
            construct = otel_stream_cli_overlays,
        ),
        yaml(
            canonical = "streamMetricsEnabled",
            omission_body = "    metricsUrl: http://localhost:4317\n",
        ),
        absence = default(default_stream_metrics_enabled),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            cli_valid = ["metrics"],
            cli_invalid = ["bogus"],
            yaml_valid = ["false", "true"],
            yaml_invalid = ["bogus"],
        ),
    )]
    stream_metrics_enabled: bool;

    /// Whether phase lifecycle and progress records stream to the live OTLP
    /// sink (wire `OtelExport.stream_timing_enabled`). YAML-only: the CLI
    /// half of the `stream*` pair rides the `--stream` fold constructor on
    /// `stream_metrics_enabled`.
    #[option(
        yaml(
            canonical = "streamTimingEnabled",
            omission_body = "    metricsUrl: http://localhost:4317\n",
        ),
        absence = default(default_stream_timing_enabled),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["false", "true"],
            yaml_invalid = ["bogus"],
        ),
    )]
    stream_timing_enabled: bool;

    /// OTLP resource attributes (wire `OtelExport.resource_attributes`
    /// through the `ResourceAttributes` operation). A CLI-only
    /// parsing-contract option: `resource_attributes_cli_overlays` parses
    /// comma-separated `KEY=VALUE` pairs from each argument.
    #[option(
        cli(
            long = "otel-resource-attributes",
            help = "Additional OpenTelemetry resource attributes (key=value) attached to exported records",
            heading = "Telemetry",
            construct = resource_attributes_cli_overlays,
        ),
        path = "benchmark.otel.resource_attributes",
        wire = derived,
        absence = default(default_cli_resource_attributes),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(cli_valid = ["team=perf"], cli_invalid = ["noequals"]),
    )]
    resource_attributes: Vec<String>;
}

/// Canonical default owner for the GenAI provider label: absent. Must equal
/// the resolved model's serde default for `provider` (the derived `Option`
/// default, cross-referenced on the field in
/// `aiperf_core::config::model::export`).
pub(crate) fn default_provider() -> Option<String> {
    None
}

/// Canonical default owner for the native OTLP queue capacity: absent, so
/// the exporter default applies. Must equal the resolved model's serde
/// default for `buffer_capacity` (the derived `Option` default,
/// cross-referenced on the field in `aiperf_core::config::model::export`).
pub(crate) fn default_buffer_capacity() -> Option<usize> {
    None
}

/// Canonical default owner for the native OTLP batch cap: absent, so the
/// exporter default applies. Must equal the resolved model's serde default
/// for `max_batch_records` (the derived `Option` default, cross-referenced
/// on the field in `aiperf_core::config::model::export`).
pub(crate) fn default_max_batch_records() -> Option<usize> {
    None
}

/// Canonical default owner for the native OTLP flush interval: absent, so
/// the exporter default applies. Must equal the resolved model's serde
/// default for `flush_interval_seconds` (the derived `Option` default,
/// cross-referenced on the field in `aiperf_core::config::model::export`).
pub(crate) fn default_flush_interval_seconds() -> Option<f64> {
    None
}

/// Canonical default owner for the metrics stream domain: enabled. Must
/// equal the resolved model's serde default for `stream_metrics_enabled`
/// (`default_true`, cross-referenced on the field in
/// `aiperf_core::config::model::export`).
pub(crate) fn default_stream_metrics_enabled() -> bool {
    true
}

/// Canonical default owner for the timing stream domain: enabled. Must
/// equal the resolved model's serde default for `stream_timing_enabled`
/// (`default_true`, cross-referenced on the field in
/// `aiperf_core::config::model::export`).
pub(crate) fn default_stream_timing_enabled() -> bool {
    true
}

/// Shared canonical validator for options whose authored grammar carries no
/// constraint beyond each surface's own type decode: every value of the
/// declared type is accepted as authored.
fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
    Ok(())
}

/// Canonical CLI validator for the `--stream` domain list: every entry is
/// one of the four accepted domains. Keeps the hand-written resolver's
/// rejection message verbatim.
fn validate_otel_stream_cli(domains: &[String]) -> anyhow::Result<()> {
    anyhow::ensure!(
        domains
            .iter()
            .all(|domain| matches!(domain.as_str(), "default" | "metrics" | "timing" | "none")),
        "--stream values must be default, metrics, timing, or none"
    );
    Ok(())
}

/// Per-option domain of the OTLP flush interval, shared by declaration
/// validation and the ordered validation pass. A non-finite interval would
/// serialize as null on the protocol-v2 wire, silently restoring the default
/// OTLP flush interval. The declared leaf type is `Option<f64>`
/// (a bare `--otel-flush-interval-seconds` authors `None`), so the validator
/// sees the authored optional, exactly like the generated YAML apply.
pub fn validate_flush_interval_seconds(value: &Option<f64>) -> anyhow::Result<()> {
    if let Some(value) = value {
        anyhow::ensure!(
            value.is_finite(),
            "--otel-flush-interval-seconds must be finite; native runs do not support infinite durations, use a large finite value"
        );
    }
    Ok(())
}

/// Resolve an authored `--stream` domain list to the (metrics, timing)
/// wire pair: `none` clears both; `default` authors both (an empty list
/// authors both too, though the `num_args = 1..` surface cannot produce
/// one); `metrics` and `timing` author their own domain.
fn resolve_otel_stream_domains(domains: &[String]) -> (bool, bool) {
    if domains.iter().any(|domain| domain == "none") {
        return (false, false);
    }
    let default = domains.is_empty() || domains.iter().any(|domain| domain == "default");
    (
        default || domains.iter().any(|domain| domain == "metrics"),
        default || domains.iter().any(|domain| domain == "timing"),
    )
}

/// Parse repeated comma-separated resource attributes. Blank segments are
/// ignored; nonblank pairs require a nonempty trimmed key and value.
fn resource_attributes_cli_overlays(
    args: &CanonicalOtelArgs,
) -> anyhow::Result<Vec<crate::resolve::options::canonical_plan::CanonicalOverlay>> {
    let mut resource_attributes = std::collections::BTreeMap::new();
    for attribute in &args.otel_resource_attributes {
        for pair in attribute
            .split(',')
            .map(str::trim)
            .filter(|pair| !pair.is_empty())
        {
            let (key, value) = anyhow::Context::context(
                pair.split_once('='),
                "--otel-resource-attributes requires KEY=VALUE",
            )?;
            let (key, value) = (key.trim(), value.trim());
            anyhow::ensure!(
                !key.is_empty(),
                "--otel-resource-attributes requires a non-empty key"
            );
            anyhow::ensure!(
                !value.is_empty(),
                "--otel-resource-attributes requires a non-empty value"
            );
            resource_attributes.insert(key.to_owned(), value.to_owned());
        }
    }
    Ok(vec![
        crate::resolve::options::canonical_plan::CanonicalOverlay::OtelField(
            crate::resolve::options::canonical_plan::OtelOverlay::ResourceAttributes(
                resource_attributes,
            ),
        ),
    ])
}

/// Canonical default owner for `--otel-resource-attributes`: none.
/// Referenced only by the generated omission test.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_cli_resource_attributes() -> Vec<String> {
    Vec::new()
}

fn otel_stream_cli_overlays(
    args: &CanonicalOtelArgs,
) -> anyhow::Result<Vec<crate::resolve::options::canonical_plan::CanonicalOverlay>> {
    let (metrics, timing) = resolve_otel_stream_domains(&args.stream);
    Ok(vec![
        crate::resolve::options::canonical_plan::CanonicalOverlay::OtelField(
            crate::resolve::options::canonical_plan::OtelOverlay::StreamMetricsEnabled(metrics),
        ),
        crate::resolve::options::canonical_plan::CanonicalOverlay::OtelField(
            crate::resolve::options::canonical_plan::OtelOverlay::StreamTimingEnabled(timing),
        ),
    ])
}

/// Whether `key` is an accepted Config-v2 spelling (canonical or alias) of
/// one of the otel owner's canonical option declarations.
///
/// Drives the two-stage decode split at the `benchmark.otel` boundary
/// (`ConfigOtelCapture::decode` in `crate::resolve::options::profile`): keyed off the
/// descriptor inventory, so it can never drift from the generated fragment's
/// serde surface.
pub fn is_canonical_yaml_key(key: &str) -> bool {
    OTEL_CANONICAL_OPTIONS.iter().any(|descriptor| {
        descriptor
            .yaml
            .is_some_and(|yaml| yaml.canonical == key || yaml.aliases.contains(&key))
    })
}

/// Accepted Config-v2 spellings of this owner's canonical options, for the
/// `benchmark.otel` unknown-key display hint (see
/// [`super::canonical_yaml_spellings_of`]).
pub fn canonical_yaml_spellings() -> Vec<&'static str> {
    super::canonical_yaml_spellings_of(OTEL_CANONICAL_OPTIONS)
}

#[cfg(test)]
mod tests {
    use super::{CanonicalOtelArgs, resource_attributes_cli_overlays};
    use crate::resolve::options::canonical_plan::{CanonicalOverlay, OtelOverlay};

    #[test]
    fn resource_attributes_split_trim_and_merge_repeated_cli_values() {
        let args = CanonicalOtelArgs {
            otel_resource_attributes: vec![
                " team = perf , region = west , expression = a=b ".to_owned(),
                "team=ignored, team=latency, , revision = current,".to_owned(),
            ],
            ..Default::default()
        };
        let overlays = resource_attributes_cli_overlays(&args).expect("valid attributes");
        let [CanonicalOverlay::OtelField(OtelOverlay::ResourceAttributes(attributes))] =
            overlays.as_slice()
        else {
            panic!("expected one resource-attributes overlay");
        };
        assert_eq!(
            attributes,
            &std::collections::BTreeMap::from([
                ("expression".to_owned(), "a=b".to_owned()),
                ("region".to_owned(), "west".to_owned()),
                ("revision".to_owned(), "current".to_owned()),
                ("team".to_owned(), "latency".to_owned()),
            ])
        );
    }

    #[test]
    fn resource_attributes_reject_missing_equals_and_empty_keys_or_values() {
        for attribute in [
            "noequals",
            "=value",
            " \t =value",
            "key=",
            "key= \t ",
            "valid=value,broken",
            "valid=value, =secret",
            "valid=value,empty= ",
        ] {
            let args = CanonicalOtelArgs {
                otel_resource_attributes: vec![attribute.to_owned()],
                ..Default::default()
            };
            let error = resource_attributes_cli_overlays(&args)
                .expect_err("malformed attributes must fail before execution");
            assert!(error.to_string().contains("--otel-resource-attributes"));
            assert!(!error.to_string().contains("secret"));
        }
    }

    /// The `--stream` domain resolution matrix: `none`
    /// clears both wire bools (even alongside another domain), `default`
    /// authors both, and `metrics`/`timing` author their own.
    #[test]
    fn stream_domains_resolve_to_the_wire_pair() {
        let resolve = |domains: &[&str]| {
            super::resolve_otel_stream_domains(
                &domains.iter().map(ToString::to_string).collect::<Vec<_>>(),
            )
        };
        assert_eq!(resolve(&["none"]), (false, false));
        assert_eq!(resolve(&["none", "metrics"]), (false, false));
        assert_eq!(resolve(&["default"]), (true, true));
        assert_eq!(resolve(&["metrics"]), (true, false));
        assert_eq!(resolve(&["timing"]), (false, true));
        assert_eq!(resolve(&["metrics", "timing"]), (true, true));
        assert_eq!(resolve(&["default", "timing"]), (true, true));
    }
}
