// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The metrics owner registration: a third partial canonical owner beyond
//! endpoint/root compiles, with plain-payload overlay variants (the
//! hand-owned environment layer in `aiperf`'s `config_env` constructs
//! `MetricsOverlay` directly, so neither the CLI constructors nor the YAML
//! apply wrap values in `AuthoredValue`), flat keys, and one-level nested
//! `<section>.<leaf>` keys. A present section materializes its resolved
//! default even when every leaf is omitted (`steadyState: {}` authors the
//! section default). The generated `#[cfg(test)]` descriptor tests cannot
//! compile under trybuild (fixtures build as bins without `--test`); they
//! are exercised through `aiperf`'s own test build instead. The macro
//! expansion refers to the declaring crate's modules through `crate::`
//! paths, so this fixture supplies minimal stand-ins for the modules
//! `aiperf` provides in production.

use aiperf_core::canonical_options;

/// Stand-in for `aiperf`'s canonical plan module. The metrics owner's
/// overlay variants carry plain payloads, so no `AuthoredValue` stand-in is
/// needed: the expansion never references it.
#[allow(dead_code)]
mod canonical_plan {
    #[derive(Default)]
    pub(crate) struct Metrics {
        pub(crate) sketch: Option<bool>,
        pub(crate) usage_diff_threshold_pct: Option<f64>,
        pub(crate) steady_state: Option<SteadyState>,
    }

    #[derive(Default)]
    pub(crate) struct SteadyState {
        pub(crate) enabled: bool,
        pub(crate) fraction: Option<f64>,
        pub(crate) hybrid_latency: bool,
    }

    pub(crate) enum MetricsOverlay {
        /// A plain declared option's generated field operation.
        Field(crate::metrics::MetricsOp),
        SteadyStateEnabled(bool),
        SteadyStateFraction(f64),
        HybridLatency(bool),
    }

    pub(crate) enum CanonicalOverlay {
        MetricsField(MetricsOverlay),
    }
}

mod metrics {
    use super::canonical_options;

    canonical_options! {
        owner = metrics;

        /// Bounded-memory sketch retention.
        ///
        /// An `Option<bool>` declaration with a `switch` CLI surface: the
        /// valueless fragment field stays a plain `bool`, and the resolved
        /// field keeps its nullability (`null` authors omission).
        #[option(
            cli(
                long = "sketch-metrics",
                help = "Enable bounded-memory sketch retention",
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

        /// Percentage difference above which a request counts as discrepant.
        #[option(
            yaml(canonical = "usageDiffThresholdPct"),
            absence = default(default_usage_diff_threshold_pct),
            validate = validate_usage_diff_threshold_pct,
            auto = forbidden,
            samples(
                yaml_valid = ["15", "0", "100"],
                yaml_invalid = ["150", "-1"],
            ),
        )]
        usage_diff_threshold_pct: Option<f64>;

        /// Enables steady-state detection and summarization.
        #[option(
            cli(
                long = "steady-state",
                help = "Enable closed-loop steady-state windowing",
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

        /// Occupancy fraction of the concurrency target defining "steady".
        #[option(
            yaml(canonical = "steadyState.fraction"),
            absence = grouped(steady_state_section_default),
            validate = validate_steady_state_fraction,
            auto = forbidden,
            samples(
                yaml_valid = ["0.9", "0"],
                yaml_invalid = ["bogus"],
            ),
        )]
        steady_state_fraction: Option<f64>;

        /// Hybrid latency mode for the steady-state window.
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
    }

    #[allow(dead_code)]
    pub(crate) fn default_sketch() -> Option<bool> {
        None
    }

    #[allow(dead_code)]
    pub(crate) fn default_usage_diff_threshold_pct() -> Option<f64> {
        None
    }

    #[allow(dead_code)]
    pub(crate) fn steady_state_section_default() -> super::canonical_plan::SteadyState {
        super::canonical_plan::SteadyState::default()
    }

    fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
        Ok(())
    }

    fn validate_usage_diff_threshold_pct(value: &Option<f64>) -> anyhow::Result<()> {
        if let Some(value) = value {
            anyhow::ensure!(
                value.is_finite() && *value >= 0.0 && *value <= 100.0,
                "benchmark.metrics.usageDiffThresholdPct must be a finite number from 0 to 100"
            );
        }
        Ok(())
    }

    fn validate_steady_state_fraction(value: &Option<f64>) -> anyhow::Result<()> {
        if let Some(value) = value {
            anyhow::ensure!(
                value.is_finite(),
                "benchmark.metrics.steadyState.fraction must be a finite number"
            );
        }
        Ok(())
    }
}

fn main() {
    struct FixtureArgs {
        canonical: metrics::CanonicalMetricsArgs,
    }

    impl FixtureArgs {
        fn try_parse_from<T: AsRef<str>>(
            argv: impl IntoIterator<Item = T>,
        ) -> Result<Self, String> {
            let argv: Vec<T> = argv.into_iter().skip(1).collect();
            let argv: Vec<&str> = argv.iter().map(AsRef::as_ref).collect();
            aiperf_core::config::authoring::cli::test_args::parse(&argv)
                .map(|canonical| Self { canonical })
        }

        fn parse_from<T: AsRef<str>>(argv: impl IntoIterator<Item = T>) -> Self {
            Self::try_parse_from(argv).expect("bind the fixture fragment")
        }
    }

    // Both switches are valueless; each bare flag pushes one plain-payload
    // overlay, and an authored value is rejected.
    let set = FixtureArgs::parse_from(["fixture", "--sketch-metrics", "--steady-state"]);
    assert!(set.canonical.sketch_metrics);
    assert!(set.canonical.steady_state);
    let overlays = set.canonical.overlays();
    assert_eq!(overlays.len(), 2);
    assert!(
        matches!(
            &overlays[0].1,
            canonical_plan::CanonicalOverlay::MetricsField(canonical_plan::MetricsOverlay::Field(
                metrics::MetricsOp::Sketch(true)
            ))
        ),
        "a metrics switch constructs a plain-payload overlay"
    );
    assert!(
        matches!(
            &overlays[1].1,
            canonical_plan::CanonicalOverlay::MetricsField(
                canonical_plan::MetricsOverlay::SteadyStateEnabled(true)
            )
        ),
        "a nested-key switch constructs its declared overlay variant"
    );
    assert!(FixtureArgs::try_parse_from(["fixture", "--sketch-metrics=true"]).is_err());
    assert!(FixtureArgs::try_parse_from(["fixture", "--steady-state=false"]).is_err());
    let absent = FixtureArgs::parse_from(["fixture"]);
    assert!(absent.canonical.overlays().is_empty());

    // Flat and nested YAML keys decode onto the closed fragment; the
    // descriptor keeps the full dotted canonical spelling.
    let yaml: metrics::CanonicalMetricsYaml = serde_json::from_str(
        r#"{"sketch": true, "usageDiffThresholdPct": 15, "steadyState": {"enabled": true, "fraction": 0.9, "hybridLatency": true}}"#,
    )
    .unwrap();
    let mut metrics = canonical_plan::Metrics::default();
    for (_, operation) in yaml.apply(&mut metrics).unwrap() {
        if let canonical_plan::CanonicalOverlay::MetricsField(
            canonical_plan::MetricsOverlay::Field(op),
        ) = operation
        {
            op.apply(&mut metrics);
        } else {
            panic!("unexpected section operation");
        }
    }
    assert_eq!(metrics.sketch, Some(true));
    assert_eq!(metrics.usage_diff_threshold_pct, Some(15.0));
    let steady_state = metrics.steady_state.unwrap();
    assert!(steady_state.enabled);
    assert_eq!(steady_state.fraction, Some(0.9));
    assert!(steady_state.hybrid_latency);

    // A present section with every leaf omitted materializes the section
    // default; an omitted section materializes nothing.
    let empty_section: metrics::CanonicalMetricsYaml =
        serde_json::from_str(r#"{"steadyState": {}}"#).unwrap();
    let mut metrics = canonical_plan::Metrics::default();
    for (_, operation) in empty_section.apply(&mut metrics).unwrap() {
        if let canonical_plan::CanonicalOverlay::MetricsField(
            canonical_plan::MetricsOverlay::Field(op),
        ) = operation
        {
            op.apply(&mut metrics);
        } else {
            panic!("unexpected section operation");
        }
    }
    let steady_state = metrics
        .steady_state
        .expect("a present section authors its default");
    assert!(!steady_state.enabled);
    assert_eq!(steady_state.fraction, None);
    assert!(!steady_state.hybrid_latency);
    let empty: metrics::CanonicalMetricsYaml = serde_json::from_str(r#"{}"#).unwrap();
    let mut metrics = canonical_plan::Metrics::default();
    for (_, operation) in empty.apply(&mut metrics).unwrap() {
        if let canonical_plan::CanonicalOverlay::MetricsField(
            canonical_plan::MetricsOverlay::Field(op),
        ) = operation
        {
            op.apply(&mut metrics);
        } else {
            panic!("unexpected section operation");
        }
    }
    assert!(metrics.steady_state.is_none());

    // The nested fragment is closed: unknown leaf keys fail to decode.
    assert!(
        serde_json::from_str::<metrics::CanonicalMetricsYaml>(r#"{"steadyState": {"bogus": 1}}"#)
            .is_err(),
        "the nested section fragment must deny unknown fields"
    );

    // Declared validators run from the grouped apply, in declaration order.
    let invalid: metrics::CanonicalMetricsYaml =
        serde_json::from_str(r#"{"usageDiffThresholdPct": 150}"#).unwrap();
    let mut metrics = canonical_plan::Metrics::default();
    let error = invalid
        .apply(&mut metrics)
        .err()
        .expect("expected rejection");
    assert!(
        format!("{error:#}").contains("usageDiffThresholdPct"),
        "the validator failure must name the canonical key: {error:#}"
    );

    assert_eq!(metrics::METRICS_CANONICAL_OPTIONS.len(), 5);
    let fraction = &metrics::METRICS_CANONICAL_OPTIONS[3];
    assert_eq!(fraction.field, "steady_state_fraction");
    assert_eq!(
        fraction.yaml.as_ref().map(|surface| surface.canonical),
        Some("steadyState.fraction")
    );
    assert!(fraction.cli.is_none());
}
