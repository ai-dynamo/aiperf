// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The cli `short`/`variant`/`pack`/`field` keys: two declarations whose
//! CLI surfaces collect different shapes yet pack into one shared overlay
//! variant (the benchmark owner's model/models pair shape). `field`
//! overrides the fragment field type verbatim, `pack` converts the authored
//! value into the overlay payload, `variant` names the shared overlay
//! variant, and `short` lands on the clap attribute. The generated
//! `#[cfg(test)]` descriptor tests cannot compile under trybuild (fixtures
//! build as bins without `--test`); they are exercised through
//! `aiperf`'s own test build instead. The macro expansion refers to the
//! declaring crate's modules through `crate::` paths, so this fixture
//! supplies minimal stand-ins for the modules `aiperf` provides in
//! production.

use aiperf_core::canonical_options;

/// Stand-in for `aiperf`'s canonical plan module.
#[allow(dead_code)]
mod canonical_plan {
    /// Stand-in for the config/CLI replacement-root pair.
    pub(crate) struct RootNode<T> {
        pub(crate) config: Option<T>,
        pub(crate) cli: Option<T>,
    }

    impl<T> Default for RootNode<T> {
        fn default() -> Self {
            Self {
                config: None,
                cli: None,
            }
        }
    }

    #[derive(Default)]
    pub(crate) struct PartialConfig {
        pub(crate) model: RootNode<String>,
        pub(crate) models: RootNode<Vec<String>>,
    }

    pub(crate) enum CanonicalOverlay {
        /// The shared variant both CLI surfaces pack into.
        ModelItems(Vec<String>),
    }
}

mod benchmark {
    use super::canonical_options;

    canonical_options! {
        owner = benchmark;

        /// One model (`-m a,b` collects a comma-separated list, packed into
        /// the shared variant).
        #[option(
            cli(
                long = "model",
                short = 'm',
                help = "One or more models (comma-separated)",
                variant = ModelItems,
                pack = pack_model_field,
                field = Vec<String>,
                value_delimiter = ','
            ),
            yaml(canonical = "model"),
            absence = default(default_model),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(
                cli_valid = ["gpt-4"],
                cli_invalid = [],
                yaml_valid = ["gpt-4"],
                yaml_invalid = ["1"],
            ),
        )]
        model: String;

        /// Several models, space-separated, packed into the shared variant.
        #[option(
            cli(
                long = "models",
                help = "Several models (space-separated)",
                variant = ModelItems,
                pack = pack_models_field,
                field = Vec<String>,
                num_args = 1..
            ),
            yaml(canonical = "models"),
            absence = default(default_models),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(
                cli_valid = ["gpt-4"],
                cli_invalid = [],
                yaml_valid = ["[\"gpt-4\", \"llama-3\"]"],
                yaml_invalid = ["1"],
            ),
        )]
        models: Vec<String>;
    }

    #[allow(dead_code)]
    fn default_model() -> Option<String> {
        None
    }

    #[allow(dead_code)]
    fn default_models() -> Option<Vec<String>> {
        None
    }

    /// The pack marker: uppercasing proves the overlay payload ran through
    /// the declared pack rather than a plain clone.
    fn pack_model_field(values: Vec<String>) -> Vec<String> {
        values
            .into_iter()
            .map(|value| value.to_uppercase())
            .collect()
    }

    fn pack_models_field(values: Vec<String>) -> Vec<String> {
        values
            .into_iter()
            .map(|value| value.to_uppercase())
            .collect()
    }

    fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
        Ok(())
    }
}

fn main() {
    struct FixtureArgs {
        canonical: benchmark::CanonicalBenchmarkArgs,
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

    // The `field` override owns the fragment field shape: a bare
    // `Vec<String>` collecting the delimited values, addressed by `-m`.
    let single = FixtureArgs::parse_from(["fixture", "-m", "gpt-4,llama-3"]);
    assert_eq!(single.canonical.model, vec!["gpt-4", "llama-3"]);
    let overlays = single.canonical.overlays();
    assert_eq!(overlays.len(), 1);
    assert!(
        matches!(
            &overlays[0].1,
            canonical_plan::CanonicalOverlay::ModelItems(values)
                if values == &["GPT-4", "LLAMA-3"]
        ),
        "the pack, not a plain clone, owns the overlay payload"
    );

    let multi = FixtureArgs::parse_from(["fixture", "--models", "gpt-4", "llama-3"]);
    assert_eq!(multi.canonical.models, vec!["gpt-4", "llama-3"]);
    let overlays = multi.canonical.overlays();
    assert_eq!(overlays.len(), 1);
    assert!(matches!(
        &overlays[0].1,
        canonical_plan::CanonicalOverlay::ModelItems(values) if values == &["GPT-4", "LLAMA-3"]
    ));

    // Both flags author the shared variant once each, in declaration order.
    let both = FixtureArgs::parse_from(["fixture", "-m", "gpt-4", "--models", "llama-3"]);
    assert_eq!(both.canonical.overlays().len(), 2);

    let absent = FixtureArgs::parse_from(["fixture"]);
    assert!(absent.canonical.model.is_empty());
    assert!(absent.canonical.overlays().is_empty());

    // The YAML side keeps the declared types (the `field` override shapes
    // only the CLI surface).
    let yaml: benchmark::CanonicalBenchmarkYaml =
        serde_json::from_str(r#"{"model": "gpt-4", "models": ["llama-3"]}"#).unwrap();
    let mut config = canonical_plan::PartialConfig::default();
    yaml.apply(&mut config).unwrap();
    assert_eq!(config.model.config.as_deref(), Some("gpt-4"));
    assert_eq!(
        config.models.config.as_deref(),
        Some(&["llama-3".to_string()][..])
    );

    assert_eq!(benchmark::BENCHMARK_CANONICAL_OPTIONS.len(), 2);
}
