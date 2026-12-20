// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Generated field operations (here through `owner = accuracy`): each
//! CLI-authored flag of a plain option emits the owner overlay's `Field`
//! variant carrying the generated `AccuracyOp`, whose `apply` writes the
//! resolved section and whose `wire` names the declaration's store. A value
//! flag over `Option<T>` carries the declared `Option<T>`; a switch over
//! `Option<T>` (here with its negation) carries the inner value and stores
//! `Some(value)`. The generated `#[cfg(test)]`
//! descriptor tests cannot compile under trybuild (fixtures build as bins
//! without `--test`); they are exercised through `aiperf`'s own test
//! build instead. The macro expansion refers to the declaring crate's modules
//! through `crate::` paths, so this fixture supplies minimal stand-ins for
//! the modules `aiperf` provides in production.

use aiperf_core::canonical_options;

/// Stand-in for `aiperf`'s canonical plan module.
#[allow(dead_code)]
mod canonical_plan {
    /// Apply-target stand-in for the resolved model the owner's options
    /// materialize onto. Field types equal the declared option types exactly.
    #[derive(Default)]
    pub(crate) struct Accuracy {
        pub(crate) benchmark: String,
        pub(crate) n_shots: Option<i64>,
        pub(crate) verbose: bool,
        pub(crate) enable_cot: Option<bool>,
    }

    /// The owner overlay: generated operations ride its `Field` variant.
    #[derive(Debug)]
    pub(crate) enum AccuracyOverlay {
        Field(crate::accuracy::AccuracyOp),
    }

    #[derive(Debug)]
    pub(crate) enum CanonicalOverlay {
        Accuracy(AccuracyOverlay),
    }
}

mod accuracy {
    use super::canonical_options;

    canonical_options! {
        owner = accuracy;

        /// Benchmark name (contract `Accuracy.benchmark`).
        #[option(
            cli(
                long = "accuracy-benchmark",
                help = "Accuracy benchmark to run",
                validate = validate_benchmark_cli
            ),
            yaml(canonical = "benchmark"),
            absence = required,
            validate = validate_benchmark,
            auto = literal,
            samples(
                cli_valid = ["mmlu"],
                cli_invalid = [""],
                yaml_valid = ["mmlu"],
                yaml_invalid = ["''"],
            ),
        )]
        benchmark: String;

        /// Few-shot count (contract `Accuracy.nShots`). Declared optional, so
        /// the overlay field is a double `Option`.
        #[option(
            cli(long = "accuracy-n-shots", help = "Few-shot examples prepended to each problem"),
            yaml(canonical = "nShots", aliases = ["n_shots"]),
            absence = default(default_n_shots),
            validate = validate_n_shots,
            auto = forbidden,
            samples(
                cli_valid = ["2"],
                cli_invalid = ["bogus"],
                yaml_valid = ["2"],
                yaml_invalid = ["-1"],
            ),
        )]
        n_shots: Option<i64>;

        /// Verbose grading log (contract `Accuracy.verbose`).
        #[option(
            cli(
                long = "accuracy-verbose",
                help = "Log every accuracy grading decision",
                shape = "switch"
            ),
            yaml(canonical = "verbose"),
            absence = default(default_verbose),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(
                yaml_valid = ["true", "false"],
                yaml_invalid = ["bogus"],
            ),
        )]
        verbose: bool;

        /// Chain-of-thought toggle (contract `Accuracy.enableCot`): a switch
        /// over `Option<bool>` with its negation.
        #[option(
            cli(
                long = "accuracy-enable-cot",
                help = "Enable chain-of-thought reasoning",
                shape = "switch",
                negation = "accuracy-no-enable-cot"
            ),
            yaml(canonical = "enableCot"),
            absence = default(default_enable_cot),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(
                yaml_valid = ["true", "false"],
                yaml_invalid = ["bogus"],
            ),
        )]
        enable_cot: Option<bool>;
    }

    #[allow(dead_code)]
    pub(crate) fn default_enable_cot() -> Option<bool> {
        None
    }

    #[allow(dead_code)]
    pub(crate) fn default_n_shots() -> Option<i64> {
        None
    }

    #[allow(dead_code)]
    pub(crate) fn default_verbose() -> bool {
        false
    }

    fn validate_benchmark(value: &String) -> anyhow::Result<()> {
        anyhow::ensure!(!value.trim().is_empty(), "benchmark must not be empty");
        Ok(())
    }

    fn validate_benchmark_cli(value: &String) -> anyhow::Result<()> {
        anyhow::ensure!(
            !value.trim().is_empty(),
            "--accuracy-benchmark must not be empty"
        );
        Ok(())
    }

    fn validate_n_shots(value: &Option<i64>) -> anyhow::Result<()> {
        if let Some(shots) = value {
            anyhow::ensure!((0..=32).contains(shots), "nShots must be between 0 and 32");
        }
        Ok(())
    }

    fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
        Ok(())
    }
}

fn main() {
    struct FixtureArgs {
        canonical: accuracy::CanonicalAccuracyArgs,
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

    // Apply every CLI-authored operation onto a default section, returning
    // the section and each operation's wire store in emission order.
    fn resolve(argv: &[&str]) -> (canonical_plan::Accuracy, Vec<&'static str>) {
        let parsed = FixtureArgs::parse_from(argv);
        parsed.canonical.validate().unwrap();
        let mut accuracy = canonical_plan::Accuracy::default();
        let mut wires = Vec::new();
        for (_, overlay) in parsed.canonical.overlays() {
            let canonical_plan::CanonicalOverlay::Accuracy(canonical_plan::AccuracyOverlay::Field(
                op,
            )) = overlay;
            wires.push(op.wire());
            op.apply(&mut accuracy);
        }
        (accuracy, wires)
    }

    // CLI fragment fields are named after the flag, not the declaration.
    let parsed = FixtureArgs::parse_from(["fixture", "--accuracy-benchmark", "mmlu"]);
    assert_eq!(
        parsed.canonical.accuracy_benchmark,
        Some("mmlu".to_string())
    );

    // Several authored values emit one operation per flag, in declaration
    // order. A value flag over `Option<i64>` stores the declared option; a
    // switch over `Option<bool>` stores `Some`.
    let (accuracy, wires) = resolve(&[
        "fixture",
        "--accuracy-benchmark",
        "mmlu",
        "--accuracy-n-shots",
        "2",
        "--accuracy-verbose",
        "--accuracy-enable-cot",
    ]);
    assert_eq!(accuracy.benchmark, "mmlu");
    assert_eq!(accuracy.n_shots, Some(2));
    assert!(accuracy.verbose);
    assert_eq!(accuracy.enable_cot, Some(true));
    assert_eq!(
        wires,
        [
            "accuracy.benchmark",
            "accuracy.n_shots",
            "accuracy.verbose",
            "accuracy.enable_cot",
        ]
    );

    // The negation authors `false` through the same operation.
    let (accuracy, wires) = resolve(&["fixture", "--accuracy-no-enable-cot"]);
    assert_eq!(accuracy.enable_cot, Some(false));
    assert_eq!(wires, ["accuracy.enable_cot"]);

    // Omission authors nothing; `Absent` is not a default.
    let absent = FixtureArgs::parse_from(["fixture"]);
    absent.canonical.validate().unwrap();
    assert!(absent.canonical.overlays().is_empty());

    // YAML authors a value per key, aliases included: each leaf becomes a
    // YAML-layer field operation, replayed onto the resolved model in
    // declaration order (the same operations the CLI surface emits).
    let yaml: accuracy::CanonicalAccuracyYaml =
        serde_json::from_str(r#"{"benchmark": "mmlu", "n_shots": 2, "verbose": true}"#).unwrap();
    let mut accuracy = canonical_plan::Accuracy::default();
    let mut wires = Vec::new();
    for (_, overlay) in yaml.apply(&mut accuracy).unwrap() {
        let canonical_plan::CanonicalOverlay::Accuracy(canonical_plan::AccuracyOverlay::Field(op)) =
            overlay;
        wires.push(op.wire());
        op.apply(&mut accuracy);
    }
    assert_eq!(accuracy.benchmark, "mmlu");
    assert_eq!(accuracy.n_shots, Some(2));
    assert!(accuracy.verbose);
    assert_eq!(
        wires,
        ["accuracy.benchmark", "accuracy.n_shots", "accuracy.verbose"]
    );

    assert_eq!(accuracy::ACCURACY_CANONICAL_OPTIONS.len(), 4);
    let n_shots = &accuracy::ACCURACY_CANONICAL_OPTIONS[1];
    assert_eq!(n_shots.field, "n_shots");
    assert!(n_shots.cli.is_some());
    assert!(n_shots.yaml.is_some());
}
