// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A flat subsection (a dotted canonical key matching no declared
//! `section(...)` item) carrying an `absence = required` leaf: the multi_run
//! owner's `convergence.metric` shape. The flat subsection keeps one
//! shape for every absence kind — the member field stays
//! `Option`-wrapped with `#[serde(default)]` so a present section missing
//! the leaf still decodes (required-ness is the owner module's hand-written
//! finalizer's business), and the apply validates and stores an authored
//! value conditionally. This pins the shape against the declared-section
//! per-absence treatment (bare field, unconditional store), which is for
//! `section(...)` members alone. The generated `#[cfg(test)]` descriptor
//! tests cannot compile under trybuild (fixtures build as bins without
//! `--test`); they are exercised through `aiperf`'s own test build
//! instead. The macro expansion refers to the declaring crate's modules
//! through `crate::` paths, so this fixture supplies minimal stand-ins for
//! the modules `aiperf` provides in production.

use aiperf_core::canonical_options;

/// Stand-in for `aiperf`'s canonical plan module.
#[allow(dead_code)]
mod canonical_plan {
    #[derive(Clone, Debug, Default)]
    pub(crate) struct Convergence {
        pub(crate) metric: Option<String>,
        pub(crate) min_runs: Option<u32>,
    }

    #[derive(Default)]
    pub(crate) struct Endpoint {
        pub(crate) convergence: Option<Convergence>,
    }

    pub(crate) enum EndpointOverlay {}

    pub(crate) enum CanonicalOverlay {}
}

mod endpoint {
    use super::canonical_options;

    canonical_options! {
        owner = endpoint;

        /// Convergence metric name, nested one section deep under
        /// `convergence`. Required once the section is authored: the owner
        /// module's finalizer fails closed when the section is present
        /// without a metric (the decoder stays permissive).
        #[option(
            yaml(canonical = "convergence.metric"),
            absence = required,
            validate = validate_convergence_metric,
            auto = forbidden,
            samples(
                yaml_valid = ["time_to_first_token"],
                yaml_invalid = ["1"],
            ),
        )]
        convergence_metric: Option<String>;

        /// Minimum trials before convergence may stop the run.
        #[option(
            yaml(canonical = "convergence.minRuns"),
            absence = grouped(convergence_section_default),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(
                yaml_valid = ["2"],
                yaml_invalid = ["bogus"],
            ),
        )]
        convergence_min_runs: Option<u32>;
    }

    #[allow(dead_code)]
    pub(crate) fn convergence_section_default() -> super::canonical_plan::Convergence {
        super::canonical_plan::Convergence::default()
    }

    fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
        Ok(())
    }

    fn validate_convergence_metric(value: &Option<String>) -> anyhow::Result<()> {
        if let Some(metric) = value {
            anyhow::ensure!(
                metric != "auto",
                "endpoint.convergence.metric does not support automatic detection"
            );
        }
        Ok(())
    }
}

fn main() {
    // The flat subsection's required leaf stays `Option`-wrapped at decode:
    // a present section missing the leaf decodes, and the apply stores
    // nothing for it (the finalizer, not the decoder, rejects the shape).
    let yaml: endpoint::CanonicalEndpointYaml =
        serde_json::from_str(r#"{"convergence": {"minRuns": 2}}"#).unwrap();
    let mut endpoint = canonical_plan::Endpoint::default();
    yaml.apply(&mut endpoint).unwrap();
    let convergence = endpoint.convergence.expect("present section materializes");
    assert_eq!(convergence.metric, None);
    assert_eq!(convergence.min_runs, Some(2));

    // An authored required leaf validates and stores through the same
    // segment.
    let yaml: endpoint::CanonicalEndpointYaml =
        serde_json::from_str(r#"{"convergence": {"metric": "time_to_first_token", "minRuns": 2}}"#)
            .unwrap();
    let mut endpoint = canonical_plan::Endpoint::default();
    yaml.apply(&mut endpoint).unwrap();
    let convergence = endpoint.convergence.expect("present section materializes");
    assert_eq!(convergence.metric.as_deref(), Some("time_to_first_token"));

    // The declared YAML validator is wired into the apply.
    let invalid: endpoint::CanonicalEndpointYaml =
        serde_json::from_str(r#"{"convergence": {"metric": "auto"}}"#).unwrap();
    let message = format!(
        "{:#}",
        invalid
            .apply(&mut canonical_plan::Endpoint::default())
            .err()
            .expect("expected rejection")
    );
    assert!(message.contains("endpoint.convergence.metric"));

    // A type error inside the flat section still fails at decode.
    assert!(
        serde_json::from_str::<endpoint::CanonicalEndpointYaml>(
            r#"{"convergence": {"metric": 1}}"#
        )
        .is_err()
    );

    // No `section(...)` item is declared: the sections static is empty.
    assert_eq!(endpoint::ENDPOINT_CANONICAL_OPTIONS.len(), 2);
    assert_eq!(endpoint::ENDPOINT_CANONICAL_SECTIONS, &[]);
}
