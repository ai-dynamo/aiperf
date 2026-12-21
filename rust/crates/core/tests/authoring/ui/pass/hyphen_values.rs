// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A value-taking CLI surface may declare `allow_hyphen_values = true` so
//! leading-hyphen spellings (negative numbers) parse as the flag's value
//! instead of being mistaken for another flag — the surface behavior the
//! hand-wired `--stats-interval` flag carries today. Declared here through
//! `owner = runtime`, which also proves the runtime owner registration's
//! generated field operation. The generated `#[cfg(test)]` descriptor tests
//! cannot compile under trybuild (fixtures build as bins without `--test`);
//! they are exercised through `aiperf`'s own test build instead. The
//! macro expansion refers to the declaring crate's modules through `crate::`
//! paths, so this fixture supplies minimal stand-ins for the modules
//! `aiperf` provides in production.

use aiperf_core::canonical_options;

/// Stand-in for `aiperf`'s canonical plan module.
#[allow(dead_code)]
mod canonical_plan {
    /// Apply-target stand-in for the resolved `Runtime` model. The field
    /// type equals the declared option type exactly.
    #[derive(Default)]
    pub(crate) struct Runtime {
        pub(crate) stats_interval: Option<f64>,
    }

    /// The owner overlay: generated operations ride its `Field` variant.
    #[derive(Debug)]
    pub(crate) enum RuntimeOverlay {
        Field(crate::runtime::RuntimeOp),
    }

    #[derive(Debug)]
    pub(crate) enum CanonicalOverlay {
        RuntimeField(RuntimeOverlay),
    }
}

mod runtime {
    use super::canonical_options;

    canonical_options! {
        owner = runtime;

        /// Stats-display interval in seconds (contract `Runtime.stats_interval`).
        #[option(
            cli(
                long = "stats-interval",
                help = "Interval between stats displays, in seconds",
                allow_hyphen_values = true,
                validate = validate_stats_interval_cli
            ),
            yaml(canonical = "stats_interval", aliases = ["statsInterval"]),
            absence = default(default_stats_interval),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(
                cli_valid = ["1", "-1"],
                cli_invalid = ["bogus"],
                yaml_valid = ["1", "-1"],
                yaml_invalid = ["'bogus'"],
            ),
        )]
        stats_interval: Option<f64>;
    }

    #[allow(dead_code)]
    pub(crate) fn default_stats_interval() -> Option<f64> {
        None
    }

    fn validate_stats_interval_cli(value: &Option<f64>) -> anyhow::Result<()> {
        if let Some(interval) = value {
            anyhow::ensure!(
                interval.is_finite() && (0.0..=1000.0).contains(interval),
                "--stats-interval must be a finite number from 0 to 1000 seconds"
            );
        }
        Ok(())
    }

    fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
        Ok(())
    }
}

fn main() {
    struct FixtureArgs {
        canonical: runtime::CanonicalRuntimeArgs,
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

    // A leading-hyphen value parses as the flag's value, not as another
    // flag: without `allow_hyphen_values` clap rejects `-1` as an
    // unexpected argument.
    let parsed = FixtureArgs::parse_from(["fixture", "--stats-interval", "-1"]);
    assert_eq!(parsed.canonical.stats_interval, Some(Some(-1.0)));
    parsed
        .canonical
        .validate()
        .err()
        .expect("expected rejection");

    // In-range values validate and construct the generated operation.
    let parsed = FixtureArgs::parse_from(["fixture", "--stats-interval", "1"]);
    assert_eq!(parsed.canonical.stats_interval, Some(Some(1.0)));
    parsed.canonical.validate().unwrap();
    let mut overlays = parsed.canonical.overlays();
    assert_eq!(overlays.len(), 1);
    let canonical_plan::CanonicalOverlay::RuntimeField(canonical_plan::RuntimeOverlay::Field(op)) =
        overlays.remove(0).1;
    assert_eq!(op.wire(), "runtime.stats_interval");
    let mut resolved = canonical_plan::Runtime::default();
    op.apply(&mut resolved);
    assert_eq!(resolved.stats_interval, Some(1.0));

    // YAML authors through the canonical key or its alias and applies onto
    // the resolved model.
    let yaml: runtime::CanonicalRuntimeYaml =
        serde_json::from_str(r#"{"statsInterval": 1.5}"#).unwrap();
    let mut runtime = canonical_plan::Runtime::default();
    for (_, operation) in yaml.apply(&mut runtime).unwrap() {
        let canonical_plan::CanonicalOverlay::RuntimeField(canonical_plan::RuntimeOverlay::Field(
            op,
        )) = operation;
        op.apply(&mut runtime);
    }
    assert_eq!(runtime.stats_interval, Some(1.5));

    assert_eq!(runtime::RUNTIME_CANONICAL_OPTIONS.len(), 1);
    let stats_interval = &runtime::RUNTIME_CANONICAL_OPTIONS[0];
    assert_eq!(stats_interval.field, "stats_interval");
    assert!(stats_interval.cli.is_some());
    assert!(stats_interval.yaml.is_some());
}
