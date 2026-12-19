// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Document-root canonical option declarations.
//!
//! One `canonical_options!` block declares every mechanical surface of each
//! Config-v2 document-root option — the private Clap field, the closed
//! decoder field, the typed `CanonicalOverlay` constructor, the descriptor
//! inventory entry, and the common-harness descriptor test cases. The root
//! owner has no overlay enum between `CanonicalOverlay` and the variant, and
//! its resolved fields carry per-field provenance on `PartialCanonicalRun`,
//! so the generated YAML apply wraps authored values in
//! `AuthoredValue::Explicit(..)`. The `decode_surface;` header additionally
//! registers the generated YAML fragment into the Config-v2 decode-surface
//! registry, so the option-surface parity gate's decode-tree walk sees the
//! canonical keys through the document root's two-stage capture. Defaults,
//! validation bodies, and
//! materialization stay as the handwritten named functions below.
//!
//! The block also carries the run-level `--artifact-dir` CLI leaf: it has no
//! Config-v2 surface (the `benchmark.artifacts.dir` key is the artifacts
//! owner's separate `dir` declaration), so it declares `wire = derived` and
//! projects the bare-payload `ArtifactDir` overlay only.

use aiperf_core::canonical_options;

canonical_options! {
    owner = root;
    options_root = crate::resolve::options;
    decode_surface = crate::resolve::options::option_surface;
    generated_cases(module = crate::resolve::options::generated_cases, feature = "test-util");

    /// Artifact output root for the run (the run-level `ArtifactDir`
    /// overlay). A CLI-only operation leaf (`wire = derived`): the
    /// materialized artifact-dir fallback is planner-owned, so the generated
    /// tests assert compile-success only. The overlay carries the bare
    /// `PathBuf` payload (`authored = false`: the `ArtifactDir` variant
    /// takes no provenance wrap). Spelled `--artifact-dir` with the visible
    /// alias `--output-artifact-dir`. The Config-v2
    /// `benchmark.artifacts.dir` key is a DIFFERENT leaf (the artifacts
    /// owner's `dir` declaration): the two surfaces of the registry's
    /// `benchmark.artifacts.dir` row deliberately stay unmerged. Declared
    /// ahead of `random_seed` so the generated overlay pass preserves the
    /// hand-written push order.
    #[option(
        cli(
            long = "artifact-dir",
            help = "Output directory for all benchmark artifacts",
            heading = "Output",
            authored = false,
            visible_aliases = ["output-artifact-dir"],
        ),
        wire = derived,
        path = "benchmark.artifacts.dir",
        absence = default(default_artifact_dir),
        validate = accept_any_authored_value,
        auto = literal,
        samples(cli_valid = ["/tmp/artifacts"], cli_invalid = []),
    )]
    artifact_dir: std::path::PathBuf;

    /// Deterministic root seed for the run's authored random decisions
    /// (generated and sampled dataset content, sampler order, arrival
    /// times, ramping and cancellation, and sweep variation and trial
    /// seeds). Config-v2 spells it `randomSeed`
    /// at the document root and accepts `random_seed` as an input-only
    /// alias. Omitted everywhere, the seed resolves to `None` and the run
    /// draws OS entropy at materialization. The native RNG backend's draws
    /// differ from the Python oracle's for the same seed;
    /// `AIPERF_RNG_BACKEND=python` selects the compatibility backend for
    /// byte-exact Python sequences where the derivation paths
    /// match; production arrivals and multi-phase runs are not covered.
    #[option(
        env(var = "AIPERF_RANDOM_SEED", type_hint = "u64", apply = crate::resolve::options::config::env::apply_random_seed),
        cli(
            long = "random-seed",
            help = "Seed the run's authored random decisions for reproducible replay (dataset, timing, and sweep streams); the native RNG backend's draws differ from Python AIPerf's — docs/rust/reproducibility.md scopes the AIPERF_RNG_BACKEND=python compatibility surface",
            heading = "Advanced",
        ),
        yaml(canonical = "randomSeed"),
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

/// Shared canonical validator for options whose authored grammar carries no
/// constraint beyond each surface's own type decode: every value of the
/// declared type is accepted as authored.
fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
    Ok(())
}

/// Canonical default owner for the run artifact root: absent (no authored
/// override), so the planner's artifact-directory fallback resolves at
/// materialization. Informational: the derived-wire omission test only
/// exercises the function.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_artifact_dir() -> Option<std::path::PathBuf> {
    None
}

/// Workload seed used when grouped runs request consistent inputs.
pub const DEFAULT_CONSISTENT_SEED: u64 = 42;

/// Resolved grouped-run context [`consistent_seed_fallback`] needs.
///
/// `consistent_seed` is the resolved `multiRun.setConsistentSeed` policy
/// (default true) and `grouped_run_seed` says the run belongs to a group — a
/// sweep of any kind, or more than one profile trial — whose members must
/// replay identically. Both are document/CLI facts a caller resolves before
/// the plan is prepared; the policy itself stays in one place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupedSeedContext {
    pub consistent_seed: bool,
    pub grouped_run_seed: bool,
}

/// Grouped cross-field canonical policy for an omitted root seed: a grouped
/// run — any sweep (adaptive search or a grid that expands to one cell) or
/// multiple profile runs — without an authored seed authors the fixed seed 42
/// so every run of the group replays identically. `seed_authored` is true when
/// the plan already carries a seed (CLI, YAML, or the environment layer); an authored seed always
/// wins, matching the oracle's `if self.random_seed is not None: return self`
/// (`config.py:1076-1089` at the pinned revision).
pub fn consistent_seed_fallback(
    seed_authored: bool,
    consistent_seed: bool,
    multiple_runs: bool,
) -> Option<crate::resolve::options::canonical_plan::CanonicalOverlay> {
    (!seed_authored && consistent_seed && multiple_runs).then(|| {
        crate::resolve::options::canonical_plan::CanonicalOverlay::RandomSeed(
            aiperf_core::config::authoring::value::AuthoredValue::Explicit(Some(
                DEFAULT_CONSISTENT_SEED,
            )),
        )
    })
}

/// Whether `key` is an accepted Config-v2 spelling (canonical or alias) of
/// one of the document root's canonical option declarations.
///
/// Drives the two-stage decode split at the document root
/// (`ConfigV2DocumentCapture` in `crate::resolve::options::profile`): keyed off the
/// descriptor inventory, so it can never drift from the generated
/// fragment's serde surface.
pub fn is_canonical_yaml_key(key: &str) -> bool {
    ROOT_CANONICAL_OPTIONS.iter().any(|descriptor| {
        descriptor
            .yaml
            .is_some_and(|yaml| yaml.canonical == key || yaml.aliases.contains(&key))
    })
}
