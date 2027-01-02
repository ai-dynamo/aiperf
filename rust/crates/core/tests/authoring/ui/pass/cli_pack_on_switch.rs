// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `pack = fn` on Boolean CLI surfaces: the function receives the authored
//! `bool` (`fn(bool) -> <payload>`) and owns the CLI overlay payload, including
//! an optional-value surface's explicit `false`. A declared Cyclopts parser is
//! carried into the generated clap field. The YAML side is untouched (the bool
//! stores directly). The generated `#[cfg(test)]`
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
    pub(crate) struct Artifacts {
        pub(crate) latency_probe: bool,
        pub(crate) optional_latency_probe: bool,
    }

    pub(crate) enum ArtifactsOverlay {
        LatencyProbe(u32),
        OptionalLatencyProbe(u32),
    }

    pub(crate) enum CanonicalOverlay {
        ArtifactsField(ArtifactsOverlay),
    }
}

mod artifacts {
    use super::canonical_options;

    canonical_options! {
        owner = artifacts;

        /// Enable the latency probe. The CLI switch packs its authored
        /// `true` into the overlay payload's enabled-tier code.
        #[option(
            cli(
                long = "latency-probe",
                help = "Enable the latency probe",
                shape = "switch",
                pack = pack_latency_probe
            ),
            yaml(canonical = "latency_probe"),
            absence = default(default_latency_probe),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(yaml_valid = ["true"], yaml_invalid = ["\"yes\""]),
        )]
        latency_probe: bool;

        /// An optional-value Boolean packs both explicit values through the
        /// declared Cyclopts converter.
        #[option(
            cli(
                long = "optional-latency-probe",
                help = "Configure the optional latency probe",
                shape = "optional_value",
                value_parser = parse_cyclopts_bool,
                pack = pack_latency_probe
            ),
            yaml(canonical = "optional_latency_probe"),
            absence = default(default_optional_latency_probe),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(
                cli_valid = ["true", "false"],
                cli_invalid = ["bogus"],
                yaml_valid = ["true"],
                yaml_invalid = ["\"yes\""],
            ),
        )]
        optional_latency_probe: bool;
    }

    #[allow(dead_code)]
    pub(crate) fn default_latency_probe() -> bool {
        false
    }

    #[allow(dead_code)]
    pub(crate) fn default_optional_latency_probe() -> bool {
        false
    }

    fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
        Ok(())
    }

    fn parse_cyclopts_bool(value: &str) -> Result<bool, String> {
        match value {
            "yes" | "true" => Ok(true),
            "no" | "false" => Ok(false),
            _ => Err(format!("unable to convert \"{value}\" into bool")),
        }
    }

    fn pack_latency_probe(value: bool) -> u32 {
        u32::from(value)
    }
}

fn main() {
    struct FixtureArgs {
        canonical: artifacts::CanonicalArtifactsArgs,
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

    // The packed switch payload rides the overlay.
    let parsed = FixtureArgs::parse_from(["fixture", "--latency-probe"]);
    parsed.canonical.validate().unwrap();
    let overlays = parsed.canonical.overlays();
    assert_eq!(overlays.len(), 1);
    match &overlays[0].1 {
        canonical_plan::CanonicalOverlay::ArtifactsField(
            canonical_plan::ArtifactsOverlay::LatencyProbe(value),
        ) => assert_eq!(*value, 1),
        _ => panic!("switch Boolean packed the wrong overlay"),
    }

    // An optional-value surface packs the explicit Boolean, and its declared
    // Cyclopts parser accepts the oracle's `no` spelling.
    let parsed = FixtureArgs::parse_from(["fixture", "--optional-latency-probe=no"]);
    assert_eq!(parsed.canonical.optional_latency_probe, Some(false));
    let overlays = parsed.canonical.overlays();
    assert_eq!(overlays.len(), 1);
    match &overlays[0].1 {
        canonical_plan::CanonicalOverlay::ArtifactsField(
            canonical_plan::ArtifactsOverlay::OptionalLatencyProbe(value),
        ) => assert_eq!(*value, 0),
        _ => panic!("optional Boolean packed the wrong overlay"),
    }

    // The YAML side stores the plain bools (the pack is CLI-only).
    let yaml: artifacts::CanonicalArtifactsYaml =
        serde_json::from_str(r#"{"latency_probe": true, "optional_latency_probe": true}"#).unwrap();
    let mut resolved = canonical_plan::Artifacts::default();
    yaml.apply(&mut resolved).unwrap();
    assert!(resolved.latency_probe);
    assert!(resolved.optional_latency_probe);
}
