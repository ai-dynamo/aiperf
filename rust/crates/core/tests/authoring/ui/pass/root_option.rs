// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A document-root canonical option declaration exercising the generated
//! Clap fragment, Config-v2 decoder fragment, overlay construction, and
//! descriptor inventory against stand-in owner modules. The root owner has
//! no overlay enum between `CanonicalOverlay` and the variant, and its
//! resolved fields carry per-field provenance (`AuthoredValue<Option<T>>`),
//! so the generated YAML apply wraps authored values in
//! `AuthoredValue::Explicit(..)`. The `Option<u64>` authored type also
//! exercises the `num_args = 1` pin: without it the fragment field's
//! `Option<Option<u64>>` would parse a bare `--random-seed` as an explicit
//! absent value. The generated `#[cfg(test)]` descriptor tests cannot
//! compile under trybuild (fixtures build as bins without `--test`); they
//! are exercised through `aiperf`'s own test build instead.

use aiperf_core::canonical_options;

/// Stand-in for `aiperf`'s canonical plan module.
#[allow(dead_code)]
mod canonical_plan {
    pub(crate) use aiperf_core::config::authoring::value::AuthoredValue;

    pub(crate) struct PartialCanonicalRun {
        pub(crate) random_seed: AuthoredValue<Option<u64>>,
    }

    impl Default for PartialCanonicalRun {
        fn default() -> Self {
            Self {
                random_seed: AuthoredValue::Absent,
            }
        }
    }

    pub(crate) enum CanonicalOverlay {
        RandomSeed(AuthoredValue<Option<u64>>),
    }
}

mod root {
    use super::canonical_options;

    canonical_options! {
        owner = root;

        /// Deterministic root seed for the run's authored random decisions.
        /// Config-v2 spells it `randomSeed` at the document root; the
        /// snake-case spelling stays an accepted alias.
        #[option(
            cli(long = "random-seed", help = "Seed the run's authored random decisions"),
            yaml(canonical = "randomSeed", aliases = ["random_seed"]),
            absence = grouped(consistent_seed_fallback),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(
                cli_valid = ["7"],
                cli_invalid = ["abc"],
                yaml_valid = ["7"],
                yaml_invalid = ["-1"],
            ),
        )]
        random_seed: Option<u64>;
    }

    fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
        Ok(())
    }

    /// Stand-in for the handwritten grouped-absence fallback the descriptor
    /// names; the macro records the name without generating a call.
    #[allow(dead_code)]
    fn consistent_seed_fallback() {}

    #[allow(dead_code)]
    pub(crate) fn is_canonical_yaml_key(key: &str) -> bool {
        // The stand-in descriptor types derive nothing, so borrow the yaml
        // surface where the real (Copy) descriptor reads it by value.
        ROOT_CANONICAL_OPTIONS.iter().any(|descriptor| {
            descriptor
                .yaml
                .as_ref()
                .is_some_and(|yaml| yaml.canonical == key || yaml.aliases.contains(&key))
        })
    }
}

fn main() {
    struct FixtureArgs {
        canonical: root::CanonicalRootArgs,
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

    let parsed = FixtureArgs::parse_from(["fixture", "--random-seed", "7"]);
    assert_eq!(parsed.canonical.random_seed, Some(Some(7)));
    parsed.canonical.validate().unwrap();
    let overlays = parsed.canonical.overlays();
    assert_eq!(overlays.len(), 1);
    assert!(matches!(
        overlays[0].1,
        canonical_plan::CanonicalOverlay::RandomSeed(canonical_plan::AuthoredValue::Explicit(
            Some(7)
        ))
    ));

    // The `num_args = 1` pin: a bare value flag must fail, not author an
    // explicit absent value.
    assert!(FixtureArgs::try_parse_from(["fixture", "--random-seed"]).is_err());

    let absent = FixtureArgs::parse_from(["fixture"]);
    absent.canonical.validate().unwrap();
    assert!(absent.canonical.overlays().is_empty());

    let yaml: root::CanonicalRootYaml = serde_json::from_str(r#"{"randomSeed": 7}"#).unwrap();
    let mut run = canonical_plan::PartialCanonicalRun::default();
    for (_, operation) in yaml.apply(&mut run).unwrap() {
        let canonical_plan::CanonicalOverlay::RandomSeed(value) = operation;
        run.random_seed = value;
    }
    assert!(matches!(
        run.random_seed,
        canonical_plan::AuthoredValue::Explicit(Some(7))
    ));

    let alias: root::CanonicalRootYaml = serde_json::from_str(r#"{"random_seed": 9}"#).unwrap();
    let mut run = canonical_plan::PartialCanonicalRun::default();
    for (_, operation) in alias.apply(&mut run).unwrap() {
        let canonical_plan::CanonicalOverlay::RandomSeed(value) = operation;
        run.random_seed = value;
    }
    assert!(matches!(
        run.random_seed,
        canonical_plan::AuthoredValue::Explicit(Some(9))
    ));

    // An explicit null decodes to no authored value: apply skips the field
    // and the resolved seed keeps its provenance (Absent).
    let null: root::CanonicalRootYaml = serde_json::from_str(r#"{"randomSeed": null}"#).unwrap();
    let mut run = canonical_plan::PartialCanonicalRun::default();
    for (_, operation) in null.apply(&mut run).unwrap() {
        let canonical_plan::CanonicalOverlay::RandomSeed(value) = operation;
        run.random_seed = value;
    }
    assert!(matches!(
        run.random_seed,
        canonical_plan::AuthoredValue::Absent
    ));

    let unknown = serde_json::from_str::<root::CanonicalRootYaml>(r#"{"unknown": 1}"#);
    assert!(unknown.is_err());

    let duplicate =
        serde_json::from_str::<root::CanonicalRootYaml>(r#"{"randomSeed": 7, "random_seed": 8}"#);
    assert!(duplicate.is_err());

    assert_eq!(root::ROOT_CANONICAL_OPTIONS.len(), 1);
    let descriptor = &root::ROOT_CANONICAL_OPTIONS[0];
    assert_eq!(descriptor.owner, "root");
    assert_eq!(descriptor.field, "random_seed");
    assert!(matches!(
        descriptor.absence,
        aiperf_core::config::authoring::descriptor::CanonicalAbsencePolicy::Grouped(
            "consistent_seed_fallback"
        )
    ));
    assert!(matches!(
        descriptor.auto,
        aiperf_core::config::authoring::descriptor::CanonicalAutoPolicy::Forbidden
    ));
    let cli = descriptor.cli.as_ref().expect("cli surface");
    assert_eq!(cli.long, "random-seed");
    let yaml = descriptor.yaml.as_ref().expect("yaml surface");
    assert_eq!(yaml.canonical, "randomSeed");
    assert_eq!(yaml.aliases, &["random_seed"]);
    assert!(root::is_canonical_yaml_key("randomSeed"));
    assert!(root::is_canonical_yaml_key("random_seed"));
    assert!(!root::is_canonical_yaml_key("randomseed"));
}
