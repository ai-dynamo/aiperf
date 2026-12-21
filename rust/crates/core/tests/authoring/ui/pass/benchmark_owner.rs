// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A benchmark-owner canonical option declaration exercising the RootNode
//! overlay shape: the generated YAML apply assigns the authored value into
//! the resolved field's `config` slot (`config.<field>.config =
//! Some(value)`), while the CLI side constructs the plain-payload direct
//! `CanonicalOverlay` variant exactly as the `DirectVariant` shape does. The
//! fixture declares one scalar value leaf (`replay_engine: String`, whose
//! explicit-null decode exercises the omission path) and one switch leaf
//! (`unsafe_override: bool`). The generated `#[cfg(test)]` descriptor tests
//! cannot compile under trybuild (fixtures build as bins without `--test`);
//! they are exercised through `aiperf`'s own test build instead.

use aiperf_core::canonical_options;

/// Stand-in for `aiperf`'s canonical plan module.
#[allow(dead_code)]
mod canonical_plan {
    /// Stand-in for the config/CLI replacement-root pair: the authored YAML
    /// value lands in `config`, the CLI overlay's apply arm lands in `cli`,
    /// and materialization resolves `cli` over `config`.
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
        pub(crate) replay_engine: RootNode<String>,
        pub(crate) unsafe_override: RootNode<bool>,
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

        /// Replay engine profile (wire `run.cfg.replay_engine`).
        /// The closed set is `trajectory` and `graph`; the literal `auto` is
        /// reserved. Absent resolves to the wire null (`None`).
        #[option(
            cli(
                long = "replay-engine",
                help = "Replay engine profile",
                validate = validate_replay_engine_cli
            ),
            yaml(canonical = "replay_engine", aliases = ["replayEngine"]),
            absence = default(default_replay_engine),
            validate = validate_replay_engine,
            auto = forbidden,
            samples(
                cli_valid = ["trajectory"],
                cli_invalid = ["bogus"],
                yaml_valid = ["graph"],
                yaml_invalid = ["bogus"],
            ),
        )]
        replay_engine: String;

        /// Override the workload safety checks (wire
        /// `run.cfg.unsafe_override`). The CLI flag is a valueless switch.
        /// Absent resolves to `false`.
        #[option(
            cli(
                long = "unsafe-override",
                help = "Override the workload safety checks",
                shape = "switch"
            ),
            yaml(canonical = "unsafe_override", aliases = ["unsafeOverride"]),
            absence = default(default_unsafe_override),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(
                yaml_valid = ["true", "false"],
                yaml_invalid = ["bogus"],
            ),
        )]
        unsafe_override: bool;
    }

    /// Canonical default owner for the replay engine: no profile selected.
    /// The generated omission test compares it through `serde_json::to_value`
    /// (the resolved wire value is the null of an absent field).
    #[allow(dead_code)]
    fn default_replay_engine() -> Option<String> {
        None
    }

    /// Canonical default owner for the unsafe override: the safety checks
    /// stay on.
    #[allow(dead_code)]
    fn default_unsafe_override() -> bool {
        false
    }

    /// Canonical validator for the replay engine profile: the literal
    /// `auto` is reserved first, then the closed set.
    fn validate_replay_engine(value: &str) -> anyhow::Result<()> {
        anyhow::ensure!(
            value != "auto",
            "benchmark.replay_engine does not support automatic detection"
        );
        anyhow::ensure!(
            matches!(value, "trajectory" | "graph"),
            "benchmark.replay_engine must be one of: trajectory, graph"
        );
        Ok(())
    }

    /// CLI-side validator for the replay engine profile, naming the flag.
    fn validate_replay_engine_cli(value: &str) -> anyhow::Result<()> {
        anyhow::ensure!(
            value != "auto",
            "--replay-engine does not support automatic detection"
        );
        anyhow::ensure!(
            matches!(value, "trajectory" | "graph"),
            "--replay-engine must be one of: trajectory, graph"
        );
        Ok(())
    }

    fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
        Ok(())
    }

    #[allow(dead_code)]
    pub(crate) fn is_canonical_yaml_key(key: &str) -> bool {
        // The stand-in descriptor types derive nothing, so borrow the yaml
        // surface where the real (Copy) descriptor reads it by value.
        BENCHMARK_CANONICAL_OPTIONS.iter().any(|descriptor| {
            descriptor
                .yaml
                .as_ref()
                .is_some_and(|yaml| yaml.canonical == key || yaml.aliases.contains(&key))
        })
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

    let parsed = FixtureArgs::parse_from([
        "fixture",
        "--replay-engine",
        "trajectory",
        "--unsafe-override",
    ]);
    assert_eq!(
        parsed.canonical.replay_engine,
        Some("trajectory".to_string())
    );
    assert!(parsed.canonical.unsafe_override);
    parsed.canonical.validate().unwrap();
    let overlays = parsed.canonical.overlays();
    assert_eq!(overlays.len(), 2);
    let mut config = canonical_plan::PartialConfig::default();
    let mut wires = Vec::new();
    for (_, overlay) in overlays {
        let canonical_plan::CanonicalOverlay::Benchmark(op) = overlay;
        wires.push(op.wire());
        op.apply(&mut config);
    }
    assert_eq!(wires, ["replay_engine", "unsafe_override"]);
    assert_eq!(config.replay_engine.cli.as_deref(), Some("trajectory"));
    assert_eq!(config.unsafe_override.cli, Some(true));
    assert!(config.replay_engine.config.is_none());

    // The CLI validator runs the auto reservation first, then the closed
    // set, both naming the flag.
    let auto = FixtureArgs::parse_from(["fixture", "--replay-engine", "auto"]);
    let message = format!(
        "{:#}",
        auto.canonical.validate().err().expect("expected rejection")
    );
    assert!(message.contains("--replay-engine does not support automatic detection"));
    let bogus = FixtureArgs::parse_from(["fixture", "--replay-engine", "bogus"]);
    let message = format!(
        "{:#}",
        bogus
            .canonical
            .validate()
            .err()
            .expect("expected rejection")
    );
    assert!(message.contains("--replay-engine must be one of: trajectory, graph"));

    let absent = FixtureArgs::parse_from(["fixture"]);
    absent.canonical.validate().unwrap();
    assert!(absent.canonical.overlays().is_empty());

    // The YAML apply assigns the resolved field's `config` slot, not the
    // field itself.
    let yaml: benchmark::CanonicalBenchmarkYaml =
        serde_json::from_str(r#"{"replay_engine": "graph", "unsafe_override": true}"#).unwrap();
    let mut config = canonical_plan::PartialConfig::default();
    for (_, operation) in yaml.apply(&mut config).unwrap() {
        let canonical_plan::CanonicalOverlay::Benchmark(op) = operation;
        op.apply(&mut config);
    }
    assert_eq!(config.replay_engine.cli.as_deref(), Some("graph"));
    assert!(config.replay_engine.config.is_none());
    assert_eq!(config.unsafe_override.cli, Some(true));

    let alias: benchmark::CanonicalBenchmarkYaml =
        serde_json::from_str(r#"{"replayEngine": "trajectory", "unsafeOverride": false}"#).unwrap();
    let mut config = canonical_plan::PartialConfig::default();
    for (_, operation) in alias.apply(&mut config).unwrap() {
        let canonical_plan::CanonicalOverlay::Benchmark(op) = operation;
        op.apply(&mut config);
    }
    assert_eq!(config.replay_engine.cli.as_deref(), Some("trajectory"));
    assert_eq!(config.unsafe_override.cli, Some(false));

    // An explicit null decodes to no authored value: apply skips the field
    // and the `config` slot stays empty.
    let null: benchmark::CanonicalBenchmarkYaml =
        serde_json::from_str(r#"{"replay_engine": null}"#).unwrap();
    let mut config = canonical_plan::PartialConfig::default();
    for (_, operation) in null.apply(&mut config).unwrap() {
        let canonical_plan::CanonicalOverlay::Benchmark(op) = operation;
        op.apply(&mut config);
    }
    assert!(config.replay_engine.cli.is_none());

    // The YAML validator names the canonical key; the auto reservation fires
    // before the closed set.
    let invalid =
        serde_json::from_str::<benchmark::CanonicalBenchmarkYaml>(r#"{"replay_engine": "bogus"}"#)
            .unwrap();
    let message = format!(
        "{:#}",
        invalid
            .apply(&mut canonical_plan::PartialConfig::default())
            .err()
            .expect("expected rejection")
    );
    assert!(message.contains("benchmark.replay_engine must be one of: trajectory, graph"));

    let unknown = serde_json::from_str::<benchmark::CanonicalBenchmarkYaml>(r#"{"unknown": 1}"#);
    assert!(unknown.is_err());

    let duplicate = serde_json::from_str::<benchmark::CanonicalBenchmarkYaml>(
        r#"{"replay_engine": "trajectory", "replayEngine": "graph"}"#,
    );
    assert!(duplicate.is_err());

    assert_eq!(benchmark::BENCHMARK_CANONICAL_OPTIONS.len(), 2);
    let descriptor = &benchmark::BENCHMARK_CANONICAL_OPTIONS[0];
    assert_eq!(descriptor.owner, "benchmark");
    assert_eq!(descriptor.field, "replay_engine");
    assert!(matches!(
        descriptor.absence,
        aiperf_core::config::authoring::descriptor::CanonicalAbsencePolicy::Default(
            "default_replay_engine"
        )
    ));
    assert!(matches!(
        descriptor.auto,
        aiperf_core::config::authoring::descriptor::CanonicalAutoPolicy::Forbidden
    ));
    let cli = descriptor.cli.as_ref().expect("cli surface");
    assert_eq!(cli.long, "replay-engine");
    let yaml = descriptor.yaml.as_ref().expect("yaml surface");
    assert_eq!(yaml.canonical, "replay_engine");
    assert_eq!(yaml.aliases, &["replayEngine"]);

    let descriptor = &benchmark::BENCHMARK_CANONICAL_OPTIONS[1];
    assert_eq!(descriptor.field, "unsafe_override");
    let cli = descriptor.cli.as_ref().expect("cli surface");
    assert_eq!(cli.long, "unsafe-override");
    let yaml = descriptor.yaml.as_ref().expect("yaml surface");
    assert_eq!(yaml.canonical, "unsafe_override");
    assert_eq!(yaml.aliases, &["unsafeOverride"]);

    assert!(benchmark::is_canonical_yaml_key("replay_engine"));
    assert!(benchmark::is_canonical_yaml_key("replayEngine"));
    assert!(benchmark::is_canonical_yaml_key("unsafe_override"));
    assert!(benchmark::is_canonical_yaml_key("unsafeOverride"));
    assert!(!benchmark::is_canonical_yaml_key("scenario"));
}
