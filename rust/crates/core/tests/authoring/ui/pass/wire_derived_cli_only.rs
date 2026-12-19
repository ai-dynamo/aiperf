// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `wire = derived` on a CLI-only option: the leaf has no YAML surface at
//! all, so the `apply = manual` requirement (a generated YAML apply would
//! imply a direct wire field) does not apply; the generated CLI tests assert
//! compile-success only. The generated `#[cfg(test)]` descriptor tests
//! cannot compile under trybuild (fixtures build as bins without `--test`);
//! they are exercised through `aiperf`'s own test build instead. The
//! macro expansion refers to the declaring crate's modules through `crate::`
//! paths, so this fixture supplies minimal stand-ins for the modules
//! `aiperf` provides in production.

use aiperf_core::canonical_options;

/// Stand-in for `aiperf`'s canonical plan module.
#[allow(dead_code)]
mod canonical_plan {
    #[derive(Default)]
    pub(crate) struct Metrics {}

    pub(crate) enum MetricsOverlay {
        SliceDurationSeconds(f64),
    }

    pub(crate) enum CanonicalOverlay {
        MetricsField(MetricsOverlay),
    }
}

mod metrics {
    use super::canonical_options;

    canonical_options! {
        owner = metrics;

        /// Slice wall-time reports into fixed windows. The CLI half projects
        /// onto a derived wire field the YAML side spells through a duration
        /// literal, so the leaf declares `wire = derived`.
        #[option(
            cli(long = "slice-duration", help = "Slice wall-time reports into fixed windows"),
            wire = derived,
            absence = grouped(slice_duration_fallback),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(cli_valid = ["30"], cli_invalid = ["abc"]),
        )]
        slice_duration_seconds: f64;
    }

    fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
        Ok(())
    }

    /// Stand-in for the hand-written grouped-absence fallback the descriptor
    /// names; the macro records the name without generating a call.
    #[allow(dead_code)]
    fn slice_duration_fallback() {}
}

fn main() {
    struct FixtureArgs {
        canonical: metrics::CanonicalMetricsArgs,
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

    let parsed = FixtureArgs::parse_from(["fixture", "--slice-duration", "30"]);
    parsed.canonical.validate().unwrap();
    let overlays = parsed.canonical.overlays();
    assert_eq!(overlays.len(), 1);
    match &overlays[0].1 {
        canonical_plan::CanonicalOverlay::MetricsField(
            canonical_plan::MetricsOverlay::SliceDurationSeconds(value),
        ) => assert_eq!(*value, 30.0),
    }

    assert!(metrics::METRICS_CANONICAL_OPTIONS[0].yaml.is_none());
}
