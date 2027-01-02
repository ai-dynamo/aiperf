// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A CLI surface may declare `visible_aliases`, which map to the clap
//! attribute verbatim: every spelling authors the same fragment field. The
//! generated `#[cfg(test)]` descriptor tests cannot compile under trybuild
//! (fixtures build as bins without `--test`); they are exercised through
//! `aiperf`'s own test build instead. The macro expansion refers to the
//! declaring crate's modules through `crate::` paths, so this fixture
//! supplies minimal stand-ins for the modules `aiperf` provides in
//! production.

use aiperf_core::canonical_options;

/// Stand-in for `aiperf`'s canonical plan module.
#[allow(dead_code)]
mod canonical_plan {
    #[derive(Default)]
    pub(crate) struct Endpoint {
        pub(crate) path: Option<String>,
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

    canonical_options! {
        owner = endpoint;

        /// URL path override.
        #[option(
            cli(
                long = "custom-endpoint",
                help = "URL path override applied to every request",
                visible_aliases = ["endpoint", "endpoint-path"],
            ),
            yaml(canonical = "path"),
            absence = default(default_path),
            validate = validate_path,
            auto = forbidden,
            samples(
                cli_valid = ["/v1/custom"],
                cli_invalid = ["auto"],
                yaml_valid = ["/v1/custom"],
                yaml_invalid = ["auto"],
            ),
        )]
        path: Option<String>;
    }

    #[allow(dead_code)]
    pub(crate) fn default_path() -> Option<String> {
        None
    }

    fn validate_path(value: &Option<String>) -> anyhow::Result<()> {
        anyhow::ensure!(
            value.as_deref() != Some("auto"),
            "endpoint.path does not support automatic detection"
        );
        Ok(())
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

    for (flag, expected) in [
        ("--custom-endpoint", "/v1/a"),
        ("--endpoint", "/v1/b"),
        ("--endpoint-path", "/v1/c"),
    ] {
        let parsed = FixtureArgs::parse_from(["fixture", flag, expected]);
        assert_eq!(
            parsed.canonical.custom_endpoint,
            Some(Some(expected.to_owned())),
            "alias {flag} must author the same fragment field"
        );
        assert_eq!(parsed.canonical.overlays().len(), 1);
    }

    assert_eq!(endpoint::ENDPOINT_CANONICAL_OPTIONS.len(), 1);
    let descriptor = &endpoint::ENDPOINT_CANONICAL_OPTIONS[0];
    assert_eq!(descriptor.field, "path");
    assert_eq!(
        descriptor.cli.as_ref().map(|cli| cli.long),
        Some("custom-endpoint")
    );
}
