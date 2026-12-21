// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An anchor-less (mutex-only) `group(...)`: the benchmark owner's
//! model/models shape. No `any_cli_authored()` is emitted (the presence and
//! conditional gates are its only consumers), and the generated
//! `enforce_group_policies()` takes no anchor parameter. The generated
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
        /// A plain declaration's generated operation on its CLI slot.
        Benchmark(crate::benchmark::BenchmarkOp),
    }
}

mod benchmark {
    use super::canonical_options;

    canonical_options! {
        owner = benchmark;

        group(
            mutex = (
                model,
                models,
                "--model cannot be combined with --models",
                "benchmark.model cannot be combined with benchmark.models",
            ),
        );

        /// One model to benchmark.
        #[option(
            cli(long = "model", help = "One model to benchmark"),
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

        /// Several models to benchmark (space-separated).
        #[option(
            cli(long = "models", help = "Several models to benchmark", num_args = 1..),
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

    // The anchor-less enforce takes no anchor parameter.
    let absent = FixtureArgs::parse_from(["fixture"]);
    absent.canonical.enforce_group_policies().unwrap();

    let one = FixtureArgs::parse_from(["fixture", "--model", "gpt-4"]);
    one.canonical.enforce_group_policies().unwrap();
    assert_eq!(one.canonical.overlays().len(), 1);
    assert!(matches!(
        &one.canonical.overlays()[0].1,
        canonical_plan::CanonicalOverlay::Benchmark(benchmark::BenchmarkOp::Model(value))
            if value == "gpt-4"
    ));

    let other = FixtureArgs::parse_from(["fixture", "--models", "gpt-4", "llama-3"]);
    other.canonical.enforce_group_policies().unwrap();
    assert_eq!(other.canonical.overlays().len(), 1);

    let both = FixtureArgs::parse_from(["fixture", "--model", "gpt-4", "--models", "llama-3"]);
    let error = both
        .canonical
        .enforce_group_policies()
        .err()
        .expect("expected rejection");
    assert!(
        format!("{error:#}").contains("--model cannot be combined with --models"),
        "the mutex message must name the CLI spellings: {error:#}"
    );

    // The YAML side decodes both keys; the pair's cross-surface mutex
    // enforcement is the owner module's hand-written business (the group
    // policy governs the CLI surface).
    let yaml: benchmark::CanonicalBenchmarkYaml =
        serde_json::from_str(r#"{"model": "gpt-4"}"#).unwrap();
    let mut config = canonical_plan::PartialConfig::default();
    for (_, overlay) in yaml.apply(&mut config).unwrap() {
        let canonical_plan::CanonicalOverlay::Benchmark(op) = overlay;
        op.apply(&mut config);
    }
    assert_eq!(config.model.cli.as_deref(), Some("gpt-4"));

    assert_eq!(benchmark::BENCHMARK_CANONICAL_OPTIONS.len(), 2);
}
