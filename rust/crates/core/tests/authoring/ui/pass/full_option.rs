// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A complete endpoint canonical option declaration exercising the generated
//! Clap fragment, Config-v2 decoder fragment, overlay construction, and
//! descriptor inventory against stand-in owner modules. The generated
//! `#[cfg(test)]` descriptor tests cannot compile under trybuild (fixtures
//! build as bins without `--test`); they are exercised through `aiperf`'s
//! own test build instead. The macro expansion refers to the declaring
//! crate's modules through `crate::` paths, so this fixture supplies minimal
//! stand-ins for the modules `aiperf` provides in production.

use aiperf_core::canonical_options;

/// Stand-in for `aiperf`'s canonical plan module.
#[allow(dead_code)]
mod canonical_plan {
    #[derive(Default)]
    pub(crate) struct Endpoint {
        pub(crate) timeout_seconds: f64,
    }

    pub(crate) enum EndpointOverlay {
        /// A plain declared option's generated field operation.
        Field(crate::endpoint::EndpointOp),
    }

    pub(crate) enum CanonicalOverlay {
        Endpoint(EndpointOverlay),
    }
}

mod endpoint {
    use super::canonical_options;

    // Expansion paths must not resolve through caller-local helpers.
    #[allow(dead_code)]
    struct Ok;
    #[allow(dead_code)]
    struct Vec;
    mod anyhow {}

    canonical_options! {
        owner = endpoint;

        /// Request timeout in seconds; 0 disables the timeout (Python oracle
        /// semantics, contract `EndpointConfig.timeout`). Spelled identically
        /// in snake and camel case, so no alias is needed.
        #[option(
            cli(
                long = "request-timeout-seconds",
                help = "Maximum time in seconds to wait for a single request to complete",
                validate = validate_timeout_seconds_cli
            ),
            yaml(canonical = "timeout"),
            absence = default(default_timeout_seconds),
            validate = validate_timeout_seconds,
            auto = forbidden,
            samples(
                cli_valid = ["5"],
                cli_invalid = ["0"],
                yaml_valid = ["30", "0"],
                yaml_invalid = ["-1"],
            ),
        )]
        timeout_seconds: f64;
    }

    #[allow(dead_code)]
    pub(crate) fn default_timeout_seconds() -> f64 {
        21_600.0
    }

    fn validate_timeout_seconds(value: &f64) -> ::anyhow::Result<()> {
        if value.is_finite() && *value >= 0.0 {
            ::std::result::Result::Ok(())
        } else {
            ::anyhow::bail!("endpoint.timeout must be finite and non-negative (0 = no timeout)")
        }
    }

    fn validate_timeout_seconds_cli(value: &f64) -> ::anyhow::Result<()> {
        if *value > 0.0 {
            ::std::result::Result::Ok(())
        } else {
            ::anyhow::bail!("--request-timeout-seconds must be positive")
        }
    }
}

fn main() {
    struct FixtureArgs {
        canonical: endpoint::CanonicalEndpointArgs,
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

    let parsed = FixtureArgs::parse_from(["fixture", "--request-timeout-seconds", "5"]);
    assert_eq!(parsed.canonical.request_timeout_seconds, Some(5.0));
    parsed.canonical.validate().unwrap();
    assert_eq!(parsed.canonical.overlays().len(), 1);

    let absent = FixtureArgs::parse_from(["fixture"]);
    absent.canonical.validate().unwrap();
    assert!(absent.canonical.overlays().is_empty());

    let invalid = FixtureArgs::try_parse_from(["fixture", "--request-timeout-seconds", "0"])
        .map(|args| args.canonical.validate());
    assert!(invalid.is_err() || invalid.is_ok_and(|result| result.is_err()));

    let yaml: endpoint::CanonicalEndpointYaml = serde_json::from_str(r#"{"timeout": 30}"#).unwrap();
    let mut endpoint = canonical_plan::Endpoint::default();
    for (_, operation) in yaml.apply(&mut endpoint).unwrap() {
        let canonical_plan::CanonicalOverlay::Endpoint(canonical_plan::EndpointOverlay::Field(op)) =
            operation;
        op.apply(&mut endpoint).unwrap();
    }
    assert_eq!(endpoint.timeout_seconds, 30.0);

    let unknown = serde_json::from_str::<endpoint::CanonicalEndpointYaml>(r#"{"unknown": 1}"#);
    assert!(unknown.is_err());

    let invalid_yaml: endpoint::CanonicalEndpointYaml =
        serde_json::from_str(r#"{"timeout": -1}"#).unwrap();
    assert!(
        invalid_yaml
            .apply(&mut canonical_plan::Endpoint::default())
            .is_err()
    );

    assert_eq!(endpoint::ENDPOINT_CANONICAL_OPTIONS.len(), 1);
    let descriptor = &endpoint::ENDPOINT_CANONICAL_OPTIONS[0];
    assert_eq!(descriptor.owner, "endpoint");
    assert_eq!(descriptor.field, "timeout_seconds");
    assert!(descriptor.cli.is_some());
    assert!(descriptor.yaml.is_some());
}
