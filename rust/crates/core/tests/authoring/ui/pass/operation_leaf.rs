// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Operation leaves: `yaml(apply = manual)` keeps the decode, the closed key
//! set, the descriptor, and the generated tests while the generated apply
//! emits validate-only (hand consumption reads the fragment field and pushes
//! at its fixed position); `wire = derived` marks the leaf as carrying
//! no direct wire field; `cli(label = true)` emits the two-arg
//! `ProfileExportPrefix(value, concat!("--", #long))` variant constructor.
//! The generated `#[cfg(test)]` descriptor tests cannot compile under
//! trybuild (fixtures build as bins without `--test`); they are exercised
//! through `aiperf`'s own test build instead. The macro expansion refers
//! to the declaring crate's modules through `crate::` paths, so this fixture
//! supplies minimal stand-ins for the modules `aiperf` provides in
//! production.

use aiperf_core::canonical_options;

/// Stand-in for `aiperf`'s canonical plan module.
#[allow(dead_code)]
mod canonical_plan {
    #[derive(Default)]
    pub(crate) struct Artifacts {}

    pub(crate) enum ArtifactsOverlay {
        ExportLevel(String),
        ProfileExportPrefix(String, &'static str),
    }

    pub(crate) enum CanonicalOverlay {
        ArtifactsField(ArtifactsOverlay),
    }
}

mod artifacts {
    use super::canonical_options;

    canonical_options! {
        owner = artifacts;

        /// Which export files to write. The closed set is validated on the
        /// CLI; the YAML side decodes and validates only, and the hand push
        /// owns the derived file-name mutation at its fixed position.
        #[option(
            cli(
                long = "export-level",
                help = "Which export files to write",
                validate = validate_export_level_cli,
                visible_aliases = ["profile-export-level"],
            ),
            yaml(canonical = "export_level", aliases = ["exportLevel"], apply = manual),
            wire = derived,
            absence = default(default_export_level),
            validate = accept_any_authored_value,
            auto = literal,
            samples(
                cli_valid = ["records"],
                cli_invalid = ["bogus"],
                yaml_valid = ["\"summary\""],
                yaml_invalid = ["42"],
            ),
        )]
        export_level: String;

        /// Export file-name prefix. The CLI overlay carries its authoring
        /// flag spelling so a later diagnostic can name it. The field name
        /// (not the YAML key) names the overlay variant.
        #[option(
            cli(
                long = "profile-export-prefix",
                help = "Export file-name prefix",
                label = true,
                visible_aliases = ["profile-export-file"],
            ),
            yaml(canonical = "prefix", apply = manual),
            wire = derived,
            absence = default(default_prefix),
            validate = accept_any_authored_value,
            auto = literal,
            samples(
                cli_valid = ["custom"],
                cli_invalid = [],
                yaml_valid = ["\"custom\""],
                yaml_invalid = ["42"],
            ),
        )]
        profile_export_prefix: String;
    }

    #[allow(dead_code)]
    pub(crate) fn default_export_level() -> String {
        "records".to_owned()
    }

    #[allow(dead_code)]
    pub(crate) fn default_prefix() -> String {
        "profile_export".to_owned()
    }

    fn validate_export_level_cli(value: &String) -> anyhow::Result<()> {
        match value.as_str() {
            "summary" | "records" | "raw" => Ok(()),
            _ => anyhow::bail!("--export-level must be one of: summary, records, raw"),
        }
    }

    fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
        Ok(())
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

    // The labeled variant carries the flag spelling it was authored with.
    for flag in ["--profile-export-prefix", "--profile-export-file"] {
        let parsed = FixtureArgs::parse_from(["fixture", flag, "custom"]);
        parsed.canonical.validate().unwrap();
        let overlays = parsed.canonical.overlays();
        assert_eq!(overlays.len(), 1);
        match &overlays[0].1 {
            canonical_plan::CanonicalOverlay::ArtifactsField(
                canonical_plan::ArtifactsOverlay::ProfileExportPrefix(value, label),
            ) => {
                assert_eq!(value, "custom");
                assert_eq!(*label, "--profile-export-prefix");
            }
            _ => panic!("expected the profile-export-prefix overlay"),
        }
    }

    // The export level overlays through the closed-set CLI validator.
    for (flag, level) in [
        ("--export-level", "records"),
        ("--profile-export-level", "summary"),
    ] {
        let parsed = FixtureArgs::parse_from(["fixture", flag, level]);
        parsed.canonical.validate().unwrap();
        let overlays = parsed.canonical.overlays();
        assert_eq!(overlays.len(), 1);
        match &overlays[0].1 {
            canonical_plan::CanonicalOverlay::ArtifactsField(
                canonical_plan::ArtifactsOverlay::ExportLevel(value),
            ) => assert_eq!(value, level),
            _ => panic!("expected the export-level overlay"),
        }
    }

    let rejected = FixtureArgs::parse_from(["fixture", "--export-level", "bogus"]);
    let error = rejected
        .canonical
        .validate()
        .err()
        .expect("expected rejection");
    assert!(error.to_string().contains("--export-level"));

    // The manual apply validates only; nothing is written to the resolved
    // struct from the generated path.
    let yaml: artifacts::CanonicalArtifactsYaml =
        serde_json::from_str(r#"{"prefix": "p", "exportLevel": "summary"}"#).unwrap();
    yaml.apply(&mut canonical_plan::Artifacts::default())
        .unwrap();

    // The YAML surface accepts any authored value at decode/apply time; the
    // closed set is owned by the hand consumption site.
    let yaml: artifacts::CanonicalArtifactsYaml =
        serde_json::from_str(r#"{"export_level": "bogus"}"#).unwrap();
    yaml.apply(&mut canonical_plan::Artifacts::default())
        .unwrap();

    assert_eq!(artifacts::ARTIFACTS_CANONICAL_OPTIONS.len(), 2);
    assert_eq!(artifacts::ARTIFACTS_CANONICAL_OPTIONS[0].transform, None);
    assert_eq!(artifacts::ARTIFACTS_CANONICAL_OPTIONS[1].transform, None);
}
