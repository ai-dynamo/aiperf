// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The accept-any samples contract: a declaration whose canonical
//! validator is the unqualified `accept_any_authored_value` accepts every
//! value of its type, so the negative-path CLI grammar has no honest sample
//! and `cli_invalid` may be empty. `cli_valid` stays required: the
//! acceptance grammar remains pinned. The generated `#[cfg(test)]`
//! descriptor tests cannot compile under trybuild (fixtures build as bins
//! without `--test`); they are exercised through `aiperf`'s own test
//! build instead. The macro expansion refers to the declaring crate's
//! modules through `crate::` paths, so this fixture supplies minimal
//! stand-ins for the modules `aiperf` provides in production.

use aiperf_core::canonical_options;

/// Stand-in for `aiperf`'s canonical plan module.
#[allow(dead_code)]
mod canonical_plan {
    #[derive(Default)]
    pub(crate) struct Endpoint {
        pub(crate) url: Option<String>,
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

        /// An accept-any string leaf: every authored value is accepted, so
        /// `cli_invalid` declares no samples.
        #[option(
            cli(
                long = "custom-endpoint-url",
                help = "Custom endpoint URL override",
            ),
            yaml(canonical = "customUrl"),
            absence = default(default_url),
            validate = accept_any_authored_value,
            auto = literal,
            samples(
                cli_valid = ["http://localhost:4317", ""],
                cli_invalid = [],
                yaml_valid = ["http://localhost:4317"],
                yaml_invalid = ["42"],
            ),
        )]
        url: Option<String>;
    }

    #[allow(dead_code)]
    pub(crate) fn default_url() -> Option<String> {
        None
    }

    fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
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

    let parsed = FixtureArgs::parse_from(["fixture", "--custom-endpoint-url", "anything at all"]);
    assert_eq!(
        parsed.canonical.custom_endpoint_url,
        Some(Some("anything at all".to_owned()))
    );
    parsed.canonical.validate().unwrap();
    assert_eq!(parsed.canonical.overlays().len(), 1);

    assert_eq!(endpoint::ENDPOINT_CANONICAL_OPTIONS.len(), 1);
    let descriptor = &endpoint::ENDPOINT_CANONICAL_OPTIONS[0];
    assert_eq!(descriptor.field, "url");
    assert!(descriptor.cli.is_some());
    assert!(descriptor.yaml.is_some());
}
