// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The fold-constructor arm: a `cli(construct = fn)` primary replaces its
//! generated CLI overlay segment with `overlays.extend(fn(self))`, gated on
//! any-presence of the primary plus its `cli_fold` members; the members keep
//! their clap fields, fragment fields, descriptors, and CLI validators but
//! emit no overlay segment of their own. The hand-written constructor names
//! any overlay variant — here a cross-owner transport variant — which the
//! same-owner `fold_into` arm cannot express. The generated `#[cfg(test)]`
//! descriptor tests cannot compile under trybuild (fixtures build as bins
//! without `--test`); they are exercised through `aiperf`'s own test
//! build instead. The macro expansion refers to the declaring crate's
//! modules through `crate::` paths, so this fixture supplies minimal
//! stand-ins for the modules `aiperf` provides in production.

use aiperf_core::canonical_options;

/// Stand-in for `aiperf`'s canonical plan module.
#[allow(dead_code)]
mod canonical_plan {
    #[derive(Default)]
    pub(crate) struct Endpoint {}

    #[derive(Debug, PartialEq)]
    pub(crate) enum Transport {
        DryRun {
            ttft_ms: Option<f64>,
            itl_ms: Option<f64>,
        },
    }

    #[derive(Debug, PartialEq)]
    pub(crate) enum CanonicalOverlay {
        Transport(Transport),
    }
}

mod endpoint {
    use super::canonical_options;

    canonical_options! {
        owner = endpoint;

        /// Enable the dry-run transport. The CLI half is a fold-constructor
        /// primary: any presence among the switch and its value members runs
        /// the hand-written constructor, which authors the cross-owner
        /// transport overlay.
        #[option(
            cli(
                long = "dry-run",
                help = "Run against the synthetic dry-run transport",
                shape = "switch",
                construct = dry_run_cli_overlays,
            ),
            absence = grouped(dry_run_cli_overlays),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(),
        )]
        dry_run: bool;

        /// Synthetic TTFT floor in milliseconds. The fold-constructor member
        /// keeps its clap field and validator but emits no overlay segment.
        #[option(
            cli(long = "dry-run-ttft-ms", help = "Synthetic TTFT floor in milliseconds"),
            cli_fold = dry_run,
            absence = grouped(dry_run_cli_overlays),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(cli_valid = ["5"], cli_invalid = ["abc"]),
        )]
        dry_run_ttft_ms: f64;

        /// Synthetic ITL floor in milliseconds.
        #[option(
            cli(long = "dry-run-itl-ms", help = "Synthetic ITL floor in milliseconds"),
            cli_fold = dry_run,
            absence = grouped(dry_run_cli_overlays),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(cli_valid = ["2"], cli_invalid = ["abc"]),
        )]
        dry_run_itl_ms: f64;
    }

    fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
        Ok(())
    }

    /// The hand-written fold constructor: the switch alone authors the
    /// transport overlay; value members fill its payload; members without
    /// the switch author nothing.
    fn dry_run_cli_overlays(
        args: &CanonicalEndpointArgs,
    ) -> Vec<crate::canonical_plan::CanonicalOverlay> {
        if !args.dry_run {
            return Vec::new();
        }
        vec![crate::canonical_plan::CanonicalOverlay::Transport(
            crate::canonical_plan::Transport::DryRun {
                ttft_ms: args.dry_run_ttft_ms,
                itl_ms: args.dry_run_itl_ms,
            },
        )]
    }
}

mod fallible {
    use super::canonical_options;
    use std::sync::atomic::{AtomicUsize, Ordering};

    pub(super) static CONSTRUCTOR_CALLS: AtomicUsize = AtomicUsize::new(0);

    canonical_options! {
        owner = endpoint;
        fallible_overlays;

        /// A parsing-contract constructor that can fail.
        #[option(
            cli(long = "broken", help = "Fail when decoded", shape = "switch", construct = broken_overlays),
            absence = grouped(broken_overlays),
            validate = accept_any_authored_value,
            auto = forbidden,
            samples(),
        )]
        broken: bool;
    }

    fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
        Ok(())
    }

    fn broken_overlays(
        _: &CanonicalEndpointArgs,
    ) -> anyhow::Result<Vec<crate::canonical_plan::CanonicalOverlay>> {
        CONSTRUCTOR_CALLS.fetch_add(1, Ordering::SeqCst);
        anyhow::bail!("constructor was evaluated")
    }
}

fn main() {
    struct FixtureArgs {
        canonical: endpoint::CanonicalEndpointArgs,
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

    // Nothing authored: the any-presence gate never fires.
    let parsed = FixtureArgs::parse_from(["fixture"]);
    parsed.canonical.validate().unwrap();
    assert!(parsed.canonical.overlays().is_empty());

    // A member alone fires the gate (any-presence); the constructor decides
    // the member without the switch authors nothing.
    let parsed = FixtureArgs::parse_from(["fixture", "--dry-run-ttft-ms", "5"]);
    parsed.canonical.validate().unwrap();
    assert!(parsed.canonical.overlays().is_empty());

    // The switch alone authors the overlay with default payload slots.
    let parsed = FixtureArgs::parse_from(["fixture", "--dry-run"]);
    parsed.canonical.validate().unwrap();
    let overlays = parsed.canonical.overlays();
    assert_eq!(overlays.len(), 1);
    match &overlays[0].1 {
        canonical_plan::CanonicalOverlay::Transport(canonical_plan::Transport::DryRun {
            ttft_ms,
            itl_ms,
        }) => {
            assert_eq!(*ttft_ms, None);
            assert_eq!(*itl_ms, None);
        }
    }

    // The members fill the constructor's payload.
    let parsed = FixtureArgs::parse_from([
        "fixture",
        "--dry-run",
        "--dry-run-ttft-ms",
        "5",
        "--dry-run-itl-ms",
        "2",
    ]);
    parsed.canonical.validate().unwrap();
    let overlays = parsed.canonical.overlays();
    assert_eq!(overlays.len(), 1);
    match &overlays[0].1 {
        canonical_plan::CanonicalOverlay::Transport(canonical_plan::Transport::DryRun {
            ttft_ms,
            itl_ms,
        }) => {
            assert_eq!(*ttft_ms, Some(5.0));
            assert_eq!(*itl_ms, Some(2.0));
        }
    }

    assert_eq!(endpoint::ENDPOINT_CANONICAL_OPTIONS.len(), 3);
    assert!(endpoint::ENDPOINT_CANONICAL_OPTIONS[1].yaml.is_none());
    assert_eq!(
        endpoint::ENDPOINT_CANONICAL_OPTIONS[1]
            .cli
            .as_ref()
            .map(|cli| cli.long),
        Some("dry-run-ttft-ms")
    );
}
