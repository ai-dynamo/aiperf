// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `detect` auto policy on an authored-wrap owner's plain `String` leaf
//! gets the generated CLI token mapping: the exact token `auto` constructs
//! provenance `Auto` ahead of the pack, every other value constructs the
//! `Explicit` wrap, and the generated `validate()` skips the strict CLI
//! validator for the token (a provenance spelling is not a value). The YAML
//! surface is `apply = manual`, so the generated apply runs only the
//! (accept-any) validator on the raw token; the hand fold owns the
//! provenance mapping. The generated `#[cfg(test)]` descriptor tests cannot
//! compile under trybuild (fixtures build as bins without `--test`); they
//! are exercised through `aiperf`'s own test build instead. The macro
//! expansion refers to the declaring crate's modules through `crate::`
//! paths, so this fixture supplies minimal stand-ins for the modules
//! `aiperf` provides in production.

use aiperf_core::canonical_options;

/// Stand-in for `aiperf`'s canonical plan module.
#[allow(dead_code)]
mod canonical_plan {
    pub(crate) use aiperf_core::config::authoring::value::AuthoredValue;

    /// Stand-in for the wire endpoint-type newtype the pack produces.
    pub(crate) struct EndpointType(pub(crate) String);

    #[derive(Default)]
    pub(crate) struct Endpoint {
        pub(crate) endpoint_type: Option<String>,
    }

    pub(crate) enum EndpointOverlay {
        EndpointType(AuthoredValue<EndpointType>),
    }

    pub(crate) enum CanonicalOverlay {
        Endpoint(EndpointOverlay),
    }
}

mod endpoint {
    use super::canonical_options;

    canonical_options! {
        owner = endpoint;

        /// A synthetic plain-`String` leaf whose `auto` spelling authors
        /// provenance `Auto`, resolved by the `endpoint_urls` detection
        /// target at prepare time. The fixture exercises the generated
        /// token mapping, not the endpoint-type semantics.
        #[option(
            cli(
                long = "endpoint-type",
                help = "Endpoint type to benchmark",
                validate = validate_endpoint_type_cli,
                pack = pack_endpoint_type,
            ),
            yaml(canonical = "type", apply = manual),
            absence = default(default_endpoint_type),
            validate = accept_any_authored_value,
            auto = detect("endpoint_urls"),
            wire = derived,
            samples(
                cli_valid = ["chat"],
                cli_invalid = [],
                yaml_valid = ["chat"],
                yaml_invalid = ["42"],
            ),
        )]
        endpoint_type: String;
    }

    #[allow(dead_code)]
    pub(crate) fn default_endpoint_type() -> String {
        "chat".to_string()
    }

    fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
        Ok(())
    }

    /// A deliberately strict CLI validator: only the closed set passes. The
    /// generated `validate()` must skip it for the exact `auto` token.
    fn validate_endpoint_type_cli(value: &String) -> anyhow::Result<()> {
        anyhow::ensure!(
            value == "chat" || value == "completions",
            "--endpoint-type must be one of: chat, completions"
        );
        Ok(())
    }

    fn pack_endpoint_type(value: String) -> super::canonical_plan::EndpointType {
        super::canonical_plan::EndpointType(value)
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

    // The exact token constructs provenance `Auto`, skipping both the pack
    // and the strict CLI validator.
    let parsed = FixtureArgs::parse_from(["fixture", "--endpoint-type", "auto"]);
    parsed.canonical.validate().unwrap();
    let overlays = parsed.canonical.overlays();
    assert_eq!(overlays.len(), 1);
    assert!(matches!(
        &overlays[0].1,
        canonical_plan::CanonicalOverlay::Endpoint(canonical_plan::EndpointOverlay::EndpointType(
            canonical_plan::AuthoredValue::Auto,
        ))
    ));

    // Any other value constructs the `Explicit` wrap through the pack.
    let parsed = FixtureArgs::parse_from(["fixture", "--endpoint-type", "chat"]);
    parsed.canonical.validate().unwrap();
    let overlays = parsed.canonical.overlays();
    assert_eq!(overlays.len(), 1);
    assert!(matches!(
        &overlays[0].1,
        canonical_plan::CanonicalOverlay::Endpoint(canonical_plan::EndpointOverlay::EndpointType(
            canonical_plan::AuthoredValue::Explicit(endpoint_type),
        )) if endpoint_type.0 == "chat"
    ));

    // The strict CLI validator still rejects every other unknown value.
    let invalid = FixtureArgs::parse_from(["fixture", "--endpoint-type", "bogus"]);
    let message = format!(
        "{:#}",
        invalid
            .canonical
            .validate()
            .err()
            .expect("expected rejection")
    );
    assert!(message.contains("--endpoint-type must be one of: chat, completions"));

    // The manual YAML surface decodes the raw token through the plain string
    // grammar, and the generated apply runs the accept-any validator only.
    let yaml: endpoint::CanonicalEndpointYaml =
        serde_json::from_str(r#"{"type": "auto"}"#).unwrap();
    assert_eq!(yaml.endpoint_type.as_deref(), Some("auto"));
    yaml.apply(&mut canonical_plan::Endpoint::default())
        .unwrap();

    let absent = FixtureArgs::parse_from(["fixture"]);
    absent.canonical.validate().unwrap();
    assert!(absent.canonical.overlays().is_empty());

    assert_eq!(endpoint::ENDPOINT_CANONICAL_OPTIONS.len(), 1);
    let descriptor = &endpoint::ENDPOINT_CANONICAL_OPTIONS[0];
    assert_eq!(descriptor.owner, "endpoint");
    assert_eq!(descriptor.field, "endpoint_type");
    assert!(matches!(
        descriptor.auto,
        aiperf_core::config::authoring::descriptor::CanonicalAutoPolicy::Detect("endpoint_urls")
    ));
}
