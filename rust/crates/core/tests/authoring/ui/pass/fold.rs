// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `fold_into = (primary, fn)` declarations: two authored bools (two CLI
//! flags and two YAML keys) fold through a named
//! `fn(Option<bool>, Option<bool>) -> Option<bool>` to one wire field. The
//! secondary keeps its clap field, decoder fragment field, descriptor, and
//! generated tests (wire tail overridden to the primary's field), but emits
//! no overlay/apply segment of its own; the primary's segments run the fold
//! fn, and `None` (neither authored) stores nothing. The generated
//! `#[cfg(test)]` descriptor tests cannot compile under trybuild (fixtures
//! build as bins without `--test`); they are exercised through `aiperf`'s
//! own test build instead. The macro expansion refers to the declaring
//! crate's modules through `crate::` paths, so this fixture supplies minimal
//! stand-ins for the modules `aiperf` provides in production.

use aiperf_core::canonical_options;

/// Stand-in for `aiperf`'s canonical plan module.
#[allow(dead_code)]
mod canonical_plan {
    #[derive(Default)]
    pub(crate) struct Artifacts {
        pub(crate) trace: bool,
    }

    pub(crate) enum ArtifactsOverlay {
        /// A plain declared option's generated field operation.
        Field(crate::artifacts::ArtifactsOp),
    }

    pub(crate) enum CanonicalOverlay {
        ArtifactsField(ArtifactsOverlay),
    }
}

mod artifacts {
    use super::canonical_options;

    canonical_options! {
        owner = artifacts;

        /// Export the HTTP trace; folds with the timing detail flag.
        #[option(
            cli(long = "export-http-trace", help = "Export the HTTP trace", shape = "switch"),
            yaml(canonical = "trace"),
            absence = default(default_trace),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(yaml_valid = ["true", "false"], yaml_invalid = ["42"]),
        )]
        trace: bool;

        /// Show per-request trace timing; implies the trace export. Folds
        /// into `trace` on both surfaces.
        #[option(
            cli(long = "show-trace-timing", help = "Show per-request trace timing", shape = "switch"),
            yaml(canonical = "show_trace_timing", aliases = ["showTraceTiming"]),
            absence = default(default_show_trace_timing),
            validate = accept_any_authored_value,
            auto = forbidden,
            fold_into = (trace, fold_trace_flags),
            samples(yaml_valid = ["true", "false"], yaml_invalid = ["\"yes\""]),
        )]
        show_trace_timing: bool;
    }

    #[allow(dead_code)]
    pub(crate) fn default_trace() -> bool {
        false
    }

    #[allow(dead_code)]
    pub(crate) fn default_show_trace_timing() -> bool {
        false
    }

    fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
        Ok(())
    }

    fn fold_trace_flags(trace: Option<bool>, show_trace_timing: Option<bool>) -> Option<bool> {
        match (trace, show_trace_timing) {
            (None, None) => None,
            (trace, timing) => Some(trace.unwrap_or(false) || timing.unwrap_or(false)),
        }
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

    // Neither flag: no overlay segment at all.
    let parsed = FixtureArgs::parse_from(["fixture"]);
    assert!(parsed.canonical.overlays().is_empty());

    // Either flag alone, or both, fold to a single `Trace(true)` overlay.
    for args in [
        vec!["fixture", "--export-http-trace"],
        vec!["fixture", "--show-trace-timing"],
        vec!["fixture", "--export-http-trace", "--show-trace-timing"],
    ] {
        let parsed = FixtureArgs::parse_from(args);
        let overlays = parsed.canonical.overlays();
        assert_eq!(overlays.len(), 1);
        match &overlays[0].1 {
            canonical_plan::CanonicalOverlay::ArtifactsField(
                canonical_plan::ArtifactsOverlay::Field(artifacts::ArtifactsOp::Trace(value)),
            ) => assert!(value),
        }
    }

    // The YAML fold accepts both spellings of the secondary key.
    let yaml: artifacts::CanonicalArtifactsYaml =
        serde_json::from_str(r#"{"showTraceTiming": true}"#).unwrap();
    let mut resolved = canonical_plan::Artifacts::default();
    for (_, operation) in yaml.apply(&mut resolved).unwrap() {
        let canonical_plan::CanonicalOverlay::ArtifactsField(
            canonical_plan::ArtifactsOverlay::Field(op),
        ) = operation;
        op.apply(&mut resolved);
    }
    assert!(resolved.trace);

    // Both keys fold; an explicit primary `false` does not suppress the
    // secondary.
    let yaml: artifacts::CanonicalArtifactsYaml =
        serde_json::from_str(r#"{"trace": false, "show_trace_timing": true}"#).unwrap();
    let mut resolved = canonical_plan::Artifacts::default();
    for (_, operation) in yaml.apply(&mut resolved).unwrap() {
        let canonical_plan::CanonicalOverlay::ArtifactsField(
            canonical_plan::ArtifactsOverlay::Field(op),
        ) = operation;
        op.apply(&mut resolved);
    }
    assert!(resolved.trace);

    // Neither key authored: the fold yields `None` and nothing is stored.
    let yaml: artifacts::CanonicalArtifactsYaml = serde_json::from_str(r"{}").unwrap();
    let mut resolved = canonical_plan::Artifacts::default();
    for (_, operation) in yaml.apply(&mut resolved).unwrap() {
        let canonical_plan::CanonicalOverlay::ArtifactsField(
            canonical_plan::ArtifactsOverlay::Field(op),
        ) = operation;
        op.apply(&mut resolved);
    }
    assert!(!resolved.trace);

    assert_eq!(artifacts::ARTIFACTS_CANONICAL_OPTIONS.len(), 2);
    assert_eq!(
        artifacts::ARTIFACTS_CANONICAL_OPTIONS[1].field,
        "show_trace_timing"
    );
}
