// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `cli(authored = false)`: one option on an authored-overlay owner opts out
//! of the generated `AuthoredValue::Explicit(..)` wrap, emitting the bare
//! payload so a hand-written apply arm can own the provenance wrap itself
//! (the root owner's run-level artifact directory, whose YAML counterpart is
//! a different owner's leaf). The generated `#[cfg(test)]` descriptor tests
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
    pub(crate) struct PartialCanonicalRun {}

    pub(crate) enum CanonicalOverlay {
        ArtifactDir(std::path::PathBuf),
    }
}

mod root {
    use super::canonical_options;

    canonical_options! {
        owner = root;

        /// Run-level artifact directory. The CLI overlay carries the bare
        /// authored path; the hand apply arm owns the provenance wrap.
        #[option(
            cli(
                long = "artifact-dir",
                help = "Write run artifacts under this directory",
                visible_aliases = ["output-artifact-dir"],
                authored = false,
            ),
            absence = grouped(artifact_dir_fallback),
            validate = accept_any_authored_value,
            auto = literal,
            samples(cli_valid = ["artifacts-out"], cli_invalid = []),
        )]
        artifact_dir: std::path::PathBuf;
    }

    fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
        Ok(())
    }

    /// Stand-in for the hand-written grouped-absence fallback the descriptor
    /// names; the macro records the name without generating a call.
    #[allow(dead_code)]
    fn artifact_dir_fallback() {}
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

    // The bare payload rides the overlay: no `AuthoredValue` wrap.
    for flag in ["--artifact-dir", "--output-artifact-dir"] {
        let parsed = FixtureArgs::parse_from(["fixture", flag, "artifacts-out"]);
        parsed.canonical.validate().unwrap();
        let overlays = parsed.canonical.overlays();
        assert_eq!(overlays.len(), 1);
        match &overlays[0].1 {
            canonical_plan::CanonicalOverlay::ArtifactDir(value) => {
                assert_eq!(value, &std::path::PathBuf::from("artifacts-out"));
            }
        }
    }

    let absent = FixtureArgs::parse_from(["fixture"]);
    absent.canonical.validate().unwrap();
    assert!(absent.canonical.overlays().is_empty());

    assert_eq!(root::ROOT_CANONICAL_OPTIONS.len(), 1);
    assert!(root::ROOT_CANONICAL_OPTIONS[0].yaml.is_none());
}
