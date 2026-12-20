// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Boolean canonical option declarations exercising the two boolean CLI
//! shapes: `optional_value` (a bare flag authors `true`, an explicit value is
//! honored) and `switch` (a valueless flag whose presence authors `true`). A
//! switch may still declare a CLI validator; it runs on the only authored
//! value (`true`) when the flag is set. The generated `#[cfg(test)]`
//! descriptor tests cannot compile under trybuild (fixtures build as bins
//! without `--test`); they are exercised through `aiperf`'s own test
//! build instead. The macro expansion refers to the declaring crate's modules
//! through `crate::` paths, so this fixture supplies minimal stand-ins for
//! the modules `aiperf` provides in production.

use aiperf_core::canonical_options;

/// Stand-in for `aiperf`'s canonical plan module.
#[allow(dead_code)]
mod canonical_plan {
    #[derive(Default)]
    pub(crate) struct Endpoint {
        pub(crate) streaming: bool,
        pub(crate) use_legacy_max_tokens: bool,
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

        /// Whether to request server-sent-events streaming.
        #[option(
            cli(
                long = "streaming",
                help = "Request server-sent-events streaming from the endpoint",
                shape = "optional_value",
                negation = "no-streaming"
            ),
            yaml(canonical = "streaming"),
            absence = default(default_streaming),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(
                cli_valid = ["true", "false"],
                cli_invalid = ["bogus"],
                yaml_valid = ["true", "false"],
                yaml_invalid = ["bogus"],
            ),
        )]
        streaming: bool;

        /// Emit `max_tokens` instead of `max_completion_tokens`. A switch may
        /// declare a CLI validator: it runs on the authored `true` when the
        /// flag is set (the only value a switch can author).
        #[option(
            cli(
                long = "use-legacy-max-tokens",
                help = "Emit max_tokens instead of max_completion_tokens",
                validate = validate_switch_value,
                shape = "switch"
            ),
            yaml(canonical = "use_legacy_max_tokens", aliases = ["useLegacyMaxTokens"]),
            absence = default(default_use_legacy_max_tokens),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(
                yaml_valid = ["true", "false"],
                yaml_invalid = ["bogus"],
            ),
        )]
        use_legacy_max_tokens: bool;
    }

    #[allow(dead_code)]
    pub(crate) fn default_streaming() -> bool {
        false
    }

    #[allow(dead_code)]
    pub(crate) fn default_use_legacy_max_tokens() -> bool {
        false
    }

    fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
        Ok(())
    }

    fn validate_switch_value(value: &bool) -> anyhow::Result<()> {
        if *value {
            Ok(())
        } else {
            anyhow::bail!("a switch authors only `true`")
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

    // `optional_value`: a bare flag authors `true`, an explicit value is
    // honored, and omission authors nothing.
    let bare = FixtureArgs::parse_from(["fixture", "--streaming"]);
    assert_eq!(bare.canonical.streaming, Some(true));
    assert_eq!(bare.canonical.overlays().len(), 1);
    let explicit = FixtureArgs::parse_from(["fixture", "--streaming", "false"]);
    assert_eq!(explicit.canonical.streaming, Some(false));
    let absent = FixtureArgs::parse_from(["fixture"]);
    assert_eq!(absent.canonical.streaming, None);
    absent.canonical.validate().unwrap();
    assert!(absent.canonical.overlays().is_empty());

    // `switch`: presence authors `true`, an authored value is rejected, and
    // the declared CLI validator runs on the authored `true`.
    let set = FixtureArgs::parse_from(["fixture", "--use-legacy-max-tokens"]);
    assert!(set.canonical.use_legacy_max_tokens);
    set.canonical.validate().unwrap();
    assert_eq!(set.canonical.overlays().len(), 1);
    assert!(
        FixtureArgs::try_parse_from(["fixture", "--use-legacy-max-tokens=true"]).is_err(),
        "a switch must reject an authored value"
    );

    // YAML authors a value for both shapes, aliases included.
    let yaml: endpoint::CanonicalEndpointYaml =
        serde_json::from_str(r#"{"streaming": true, "useLegacyMaxTokens": true}"#).unwrap();
    let mut endpoint = canonical_plan::Endpoint::default();
    for (_, operation) in yaml.apply(&mut endpoint).unwrap() {
        let canonical_plan::CanonicalOverlay::Endpoint(canonical_plan::EndpointOverlay::Field(op)) =
            operation;
        op.apply(&mut endpoint).unwrap();
    }
    assert!(endpoint.streaming);
    assert!(endpoint.use_legacy_max_tokens);

    assert_eq!(
        endpoint::ENDPOINT_CANONICAL_OPTIONS[0]
            .cli
            .unwrap()
            .negation,
        Some("no-streaming")
    );
    assert_eq!(endpoint::ENDPOINT_CANONICAL_OPTIONS.len(), 2);
    let switch = &endpoint::ENDPOINT_CANONICAL_OPTIONS[1];
    assert_eq!(switch.field, "use_legacy_max_tokens");
    assert!(switch.cli.is_some());
    assert!(switch.yaml.is_some());
}
