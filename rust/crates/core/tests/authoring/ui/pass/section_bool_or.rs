// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `union = bool_or` section with a CLI switch: the endpoint owner's
//! resetKvCache shape. The top-fragment section field decodes
//! `ConfigBoolOr` (a bare bool flag or the section struct), the section
//! apply spells each variant's store (absent stores nothing, `Flag(false)`
//! clears, `Flag(true)` materializes the section default, `Config` runs
//! each member's apply), and the CLI side emits the valueless switch plus
//! the CLI-surfaced member flags, any presence constructing the declared
//! wire struct as a struct literal. The generated `#[cfg(test)]` descriptor
//! tests cannot compile under trybuild (fixtures build as bins without
//! `--test`); they are exercised through `aiperf`'s own test build
//! instead. The macro expansion refers to the declaring crate's modules
//! through `crate::` paths, so this fixture supplies minimal stand-ins for
//! the modules `aiperf` provides in production.

use aiperf_core::canonical_options;

/// Stand-in for `aiperf`'s canonical plan module.
#[allow(dead_code)]
mod canonical_plan {
    /// The wire/resolved struct the section's CLI overlay construction
    /// authors and the YAML apply materializes.
    #[derive(Clone, Debug, Default)]
    pub(crate) struct ResetKvCacheConfig {
        pub(crate) timeout_seconds: Option<f64>,
        pub(crate) path: Option<String>,
    }

    #[derive(Default)]
    pub(crate) struct Endpoint {
        pub(crate) reset_kv_cache: Option<ResetKvCacheConfig>,
    }

    pub(crate) enum EndpointOverlay {
        ResetKvCache(Option<ResetKvCacheConfig>),
    }

    pub(crate) enum CanonicalOverlay {
        Endpoint(EndpointOverlay),
    }
}

/// Stand-in for `aiperf`'s `ConfigBoolOr` untagged union: a bare bool
/// flag or the section struct. The generated union section code references
/// it through its owning module, without an import in the declaration module.
mod config_shapes {
    #[derive(Clone, Debug, serde::Deserialize)]
    #[serde(untagged)]
    pub(crate) enum ConfigBoolOr<T> {
        Flag(bool),
        Config(T),
    }
}

mod endpoint {
    use super::canonical_options;

    canonical_options! {
        owner = endpoint;

        section(
            key = "resetKvCache",
            aliases = ["reset_kv_cache"],
            union = bool_or,
            cli_switch = "reset-kv-cache",
            cli_switch_help = "Reset the KV cache between benchmark runs",
            wire = crate::canonical_plan::ResetKvCacheConfig,
        );

        /// Timeout for one reset request (wire `Option<f64>` member: the
        /// bare declaration type Some-wraps its store).
        #[option(
            cli(
                long = "reset-kv-cache-timeout-seconds",
                help = "Timeout for one KV-cache reset request"
            ),
            yaml(canonical = "resetKvCache.timeoutSeconds"),
            absence = grouped(reset_kv_cache_section_default),
            validate = validate_reset_kv_cache_timeout_seconds,
            auto = forbidden,
            samples(
                cli_valid = ["5"],
                cli_invalid = ["0"],
                yaml_valid = ["30"],
                yaml_invalid = ["-1"],
            ),
        )]
        reset_kv_cache_timeout_seconds: f64;

        /// Override the reset endpoint path (YAML-only member).
        #[option(
            yaml(canonical = "resetKvCache.path"),
            absence = grouped(reset_kv_cache_section_default),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(
                yaml_valid = ["/admin/reset_kv"],
                yaml_invalid = ["1"],
            ),
        )]
        reset_kv_cache_path: Option<String>;
    }

    /// Descriptor record of the section's wire-struct default owner (the
    /// union materializes `Default::default()`; this names the policy).
    #[allow(dead_code)]
    pub(crate) fn reset_kv_cache_section_default() -> super::canonical_plan::ResetKvCacheConfig {
        super::canonical_plan::ResetKvCacheConfig::default()
    }

    fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
        Ok(())
    }

    fn validate_reset_kv_cache_timeout_seconds(value: &f64) -> anyhow::Result<()> {
        anyhow::ensure!(
            value.is_finite() && *value > 0.0,
            "endpoint.resetKvCache.timeoutSeconds must be a positive finite number"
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

    // The switch alone authors the wire struct with every member `None`.
    let set = FixtureArgs::parse_from(["fixture", "--reset-kv-cache"]);
    assert!(set.canonical.reset_kv_cache);
    let overlays = set.canonical.overlays();
    assert_eq!(overlays.len(), 1);
    match &overlays[0].1 {
        canonical_plan::CanonicalOverlay::Endpoint(
            canonical_plan::EndpointOverlay::ResetKvCache(config),
        ) => {
            let config = config.as_ref().expect("CLI section authors a config");
            assert_eq!(config.timeout_seconds, None);
            assert_eq!(config.path, None);
        }
    }

    // A member flag alone authors the struct with the member's value; the
    // YAML-only member fills `None`.
    let member = FixtureArgs::parse_from(["fixture", "--reset-kv-cache-timeout-seconds", "5"]);
    let overlays = member.canonical.overlays();
    assert_eq!(overlays.len(), 1);
    match &overlays[0].1 {
        canonical_plan::CanonicalOverlay::Endpoint(
            canonical_plan::EndpointOverlay::ResetKvCache(config),
        ) => {
            let config = config.as_ref().expect("CLI section authors a config");
            assert_eq!(config.timeout_seconds, Some(5.0));
            assert_eq!(config.path, None);
        }
    }

    // Switch and member together author one struct; neither authors none.
    let both = FixtureArgs::parse_from([
        "fixture",
        "--reset-kv-cache",
        "--reset-kv-cache-timeout-seconds",
        "2.5",
    ]);
    assert_eq!(both.canonical.overlays().len(), 1);
    let absent = FixtureArgs::parse_from(["fixture"]);
    assert!(absent.canonical.overlays().is_empty());

    // `Flag(false)` clears a struct an earlier surface authored; the absent
    // section stores nothing at all.
    let flag_off: endpoint::CanonicalEndpointYaml =
        serde_json::from_str(r#"{"resetKvCache": false}"#).unwrap();
    let mut endpoint = canonical_plan::Endpoint::default();
    flag_off.apply(&mut endpoint).unwrap();
    assert!(endpoint.reset_kv_cache.is_none());

    // `Flag(true)` materializes the section default.
    let flag_on: endpoint::CanonicalEndpointYaml =
        serde_json::from_str(r#"{"resetKvCache": true}"#).unwrap();
    let mut endpoint = canonical_plan::Endpoint::default();
    flag_on.apply(&mut endpoint).unwrap();
    let config = endpoint
        .reset_kv_cache
        .expect("Flag(true) materializes the section default");
    assert_eq!(config.timeout_seconds, None);
    assert_eq!(config.path, None);

    // The struct form runs each member's apply: the bare member Some-wraps
    // its store, the `Option` member assigns directly.
    let configured: endpoint::CanonicalEndpointYaml = serde_json::from_str(
        r#"{"resetKvCache": {"timeoutSeconds": 30, "path": "/admin/reset_kv"}}"#,
    )
    .unwrap();
    let mut endpoint = canonical_plan::Endpoint::default();
    configured.apply(&mut endpoint).unwrap();
    let config = endpoint.reset_kv_cache.expect("Config materializes");
    assert_eq!(config.timeout_seconds, Some(30.0));
    assert_eq!(config.path.as_deref(), Some("/admin/reset_kv"));

    // The section alias decodes onto the same field.
    let alias: endpoint::CanonicalEndpointYaml =
        serde_json::from_str(r#"{"reset_kv_cache": true}"#).unwrap();
    let mut endpoint = canonical_plan::Endpoint::default();
    alias.apply(&mut endpoint).unwrap();
    assert!(endpoint.reset_kv_cache.is_some());

    // The absent section stores nothing.
    let empty: endpoint::CanonicalEndpointYaml = serde_json::from_str(r"{}").unwrap();
    let mut endpoint = canonical_plan::Endpoint::default();
    empty.apply(&mut endpoint).unwrap();
    assert!(endpoint.reset_kv_cache.is_none());

    // The member validator runs inside the `Config` arm.
    let invalid: endpoint::CanonicalEndpointYaml =
        serde_json::from_str(r#"{"resetKvCache": {"timeoutSeconds": -1}}"#).unwrap();
    let message = format!(
        "{:#}",
        invalid
            .apply(&mut canonical_plan::Endpoint::default())
            .err()
            .expect("expected rejection")
    );
    assert!(message.contains("endpoint.resetKvCache.timeoutSeconds"));

    // The closed section fragment denies unknown member keys.
    assert!(
        serde_json::from_str::<endpoint::CanonicalEndpointYaml>(
            r#"{"resetKvCache": {"bogus": 1}}"#
        )
        .is_err()
    );

    // Inventory: two member descriptors plus the section's own entry, which
    // carries the switch surface and the unanimous grouped policy record.
    assert_eq!(endpoint::ENDPOINT_CANONICAL_OPTIONS.len(), 3);
    let section = &endpoint::ENDPOINT_CANONICAL_OPTIONS[2];
    assert_eq!(section.field, "reset_kv_cache");
    assert_eq!(section.rust_type, "CanonicalEndpointResetKvCacheYaml");
    let yaml = section.yaml.as_ref().expect("section yaml surface");
    assert_eq!(yaml.canonical, "resetKvCache");
    assert_eq!(yaml.aliases, &["reset_kv_cache"]);
    let cli = section.cli.as_ref().expect("section cli switch surface");
    assert_eq!(cli.long, "reset-kv-cache");
    assert!(matches!(
        section.absence,
        aiperf_core::config::authoring::descriptor::CanonicalAbsencePolicy::Grouped(
            "reset_kv_cache_section_default"
        )
    ));
    assert_eq!(
        endpoint::ENDPOINT_CANONICAL_SECTIONS,
        &[("resetKvCache", &["reset_kv_cache"][..])]
    );
}
