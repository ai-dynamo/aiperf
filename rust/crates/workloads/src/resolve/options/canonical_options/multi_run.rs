// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Multi-run canonical option declarations.
//!
//! One `canonical_options!` block declares every mechanical surface of each
//! migrated `multiRun` option — the private Clap field, the closed Config-v2
//! decoder field, the descriptor inventory entry, and the common-harness
//! descriptor test cases. Profile compilation reads the CLI side from the
//! fragment fields directly; the owner emits no plan overlay.
//! The `decode_surface;` header additionally registers the generated YAML
//! fragment into the Config-v2 decode-surface registry, so the
//! option-surface parity gate's decode-tree walk sees the canonical keys
//! (including the one-level nested `convergence` section, whose generated
//! `CanonicalMultiRunConvergenceYaml` fragment is registered the same way).
//!
//! The `multiRun` section is profile-compilation policy, not wire surface:
//! it feeds `MultiRunConfig` at profile compilation and is
//! never serialized into the `BenchmarkRun`. The generated common-harness
//! tests therefore assert against a synthetic document the harness builds
//! from the compiled `MultiRunConfig`, not the protocol-v2 request. Every
//! leaf is canonical; the hand-owned regular side of the two-stage
//! `ConfigMultiRunCapture` decode is empty and stays only for the
//! `split_into` parity-gate registration, the regular-side-first decode
//! order, and the `convergence: {}` presence marker the fail-closed metric
//! check reads. The canonical spellings are the oracle's camelCase
//! spellings with no aliases — the hand-written `ConfigMultiRun` accepted no
//! aliases, so widening the grammar would change the accepted surface.
//!
//! `setConsistentSeed` resolves to a policy bool that feeds only the root
//! seed's grouped fallback (`crate::resolve::options::canonical_options::root::consistent_seed_fallback`),
//! never the wire `BenchmarkRun` directly. To keep the leaf on the same
//! synthetic-document assertion surface as its siblings, the resolved value
//! rides `MultiRunConfig` and the fallback reads it from there.
//!
//! The multi-run overlay carries plain payloads, not `AuthoredValue<T>`, so
//! this owner registers `yaml_apply_authored: false` and
//! `cli_overlay_authored: false` in the macro's owner table. Defaults,
//! validation bodies, and materialization stay as the handwritten named
//! functions below.

use aiperf_core::canonical_options;
use aiperf_core::registry::registry_id::normalize_ident;

canonical_options! {
    owner = multi_run;
    options_root = crate::resolve::options;
    decode_surface = crate::resolve::options::option_surface;
    generated_cases(module = crate::resolve::options::generated_cases, feature = "test-util");

    /// Trial count (contract `MultiRun.numRuns`). YAML and CLI both author
    /// it; the CLI flag is `--num-profile-runs`. Absent selects the native
    /// default (1).
    #[option(
        cli(
            long = "num-profile-runs",
            help = "Number of times to repeat the profile (trials per sweep coordinate)",
            heading = "Sweeps and Search",
            validate = validate_multi_run_num_runs_cli
        ),
        yaml(canonical = "numRuns"),
        absence = default(default_multi_run_num_runs),
        validate = validate_multi_run_num_runs,
        auto = forbidden,
        samples(
            cli_valid = ["3"],
            cli_invalid = ["0", "11"],
            yaml_valid = ["3"],
            yaml_invalid = ["bogus"],
        ),
    )]
    num_runs: Option<u32>;

    /// Cooldown between trials in seconds (contract
    /// `MultiRun.cooldownSeconds`). The CLI flag is
    /// `--profile-run-cooldown-seconds`; its range rule rejects non-finite
    /// spellings through the interval containment, matching the hand-written
    /// ensure verbatim. Absent selects the native default (0). The
    /// `cli_invalid` sample is a positive out-of-range value: the flag
    /// declares no `allow_hyphen_values` (the hand-written flag had none), so
    /// a negative spelling like `-1` is rejected by Clap as an unexpected
    /// argument and never reaches the validator.
    #[option(
        cli(
            long = "profile-run-cooldown-seconds",
            help = "Cooldown in seconds between repeated profile trials",
            heading = "Sweeps and Search",
            validate = validate_multi_run_cooldown_seconds_cli
        ),
        yaml(canonical = "cooldownSeconds"),
        absence = default(default_multi_run_cooldown_seconds),
        validate = validate_multi_run_cooldown_seconds,
        auto = forbidden,
        samples(
            cli_valid = ["5"],
            cli_invalid = ["90000"],
            yaml_valid = ["5"],
            yaml_invalid = ["bogus"],
        ),
    )]
    cooldown_seconds: Option<f64>;

    /// Confidence level for the convergence confidence interval (contract
    /// `MultiRun.confidenceLevel`). Absent selects the native default (0.95).
    #[option(
        cli(
            long = "confidence-level",
            help = "Confidence level for convergence confidence intervals",
            heading = "Sweeps and Search",
            validate = validate_multi_run_confidence_level_cli
        ),
        yaml(canonical = "confidenceLevel"),
        absence = default(default_multi_run_confidence_level),
        validate = validate_multi_run_confidence_level,
        auto = forbidden,
        samples(
            cli_valid = ["0.99"],
            cli_invalid = ["0", "1.5"],
            yaml_valid = ["0.99"],
            yaml_invalid = ["bogus"],
        ),
    )]
    confidence_level: Option<f64>;

    /// Skip the warmup trial after the first run (contract
    /// `MultiRun.disableWarmupAfterFirst`). The CLI affirm flag is
    /// `--profile-run-disable-warmup-after-first` with the
    /// `--no-profile-run-disable-warmup-after-first` negation; either
    /// spelling requires `--num-profile-runs` greater than 1 (the
    /// cross-field ensure stays in the hand-written merge). Absent selects
    /// the native default (true: the first run warms, the rest measure
    /// steady state).
    #[option(
        cli(
            long = "profile-run-disable-warmup-after-first",
            help = "Disable warmup runs after the first trial so later trials measure steady state",
            heading = "Sweeps and Search",
            shape = "switch",
            negation = "no-profile-run-disable-warmup-after-first"
        ),
        yaml(canonical = "disableWarmupAfterFirst"),
        absence = default(default_multi_run_disable_warmup_after_first),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
    )]
    disable_warmup_after_first: Option<bool>;

    /// Pin one seed across the runs of a multi-run group (contract
    /// `MultiRun.setConsistentSeed`). The CLI affirm flag is
    /// `--set-consistent-seed` with the `--no-set-consistent-seed` negation;
    /// either spelling requires a sweep or `--num-profile-runs` greater than
    /// 1 (the cross-field ensure stays in the hand-written merge). Absent
    /// selects the native default (true). The resolved value feeds only the
    /// root seed's grouped fallback — a multi-run group without an authored
    /// `randomSeed` is pinned to 42 — so the synthetic document projects it
    /// from `MultiRunConfig.consistent_seed` (see the module doc).
    #[option(
        cli(
            long = "set-consistent-seed",
            help = "Use one consistent seed across trials (a multi-run group without an authored seed is pinned to 42)",
            heading = "Sweeps and Search",
            shape = "switch",
            negation = "no-set-consistent-seed"
        ),
        yaml(canonical = "setConsistentSeed"),
        absence = default(default_multi_run_set_consistent_seed),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
    )]
    set_consistent_seed: Option<bool>;

    /// Vary the seed per trial (contract `MultiRun.varySeedPerTrial`). The
    /// CLI affirm flag is `--vary-seed-per-trial` with the
    /// `--no-vary-seed-per-trial` negation. Absent selects the native
    /// default (false: one seed is reused across trials).
    #[option(
        cli(
            long = "vary-seed-per-trial",
            help = "Vary the seed per trial to capture input- and runtime-noise variance",
            heading = "Sweeps and Search",
            shape = "switch",
            negation = "no-vary-seed-per-trial"
        ),
        yaml(canonical = "varySeedPerTrial"),
        absence = default(default_multi_run_vary_seed_per_trial),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true", "false"],
            yaml_invalid = ["bogus"],
        ),
    )]
    vary_seed_per_trial: Option<bool>;

    /// Convergence metric name (contract `Convergence.metric`), nested one
    /// section deep under `convergence`. Required once the convergence
    /// section is authored: the finalizer fails closed when the section is
    /// present without a metric. `auto` is reserved because the grammar has
    /// no automatic metric detection. The `yaml_invalid` sample is a type
    /// error rather than the reserved `auto`, because the generated
    /// assertion requires the message to name the dotted canonical key
    /// `convergence.metric` and the verbatim `auto` message uses spaces; the
    /// `auto` reservation stays covered by the generated auto-forbidden
    /// test.
    #[option(
        cli(
            long = "convergence-metric",
            help = "Metric that drives adaptive early-stop convergence",
            heading = "Sweeps and Search",
            validate = validate_convergence_metric_cli
        ),
        yaml(canonical = "convergence.metric"),
        absence = required,
        validate = validate_convergence_metric,
        auto = forbidden,
        samples(
            cli_valid = ["time_to_first_token"],
            cli_invalid = ["auto", ""],
            yaml_valid = ["time_to_first_token"],
            yaml_invalid = ["1"],
        ),
    )]
    convergence_metric: Option<String>;

    /// Minimum trials before convergence may stop the run (contract
    /// `Convergence.minRuns`), nested under `convergence`. YAML-only: no CLI
    /// flag authors it. The authored value must not exceed the resolved
    /// `numRuns`; that cross-field rule stays in the hand-written merge.
    #[option(
        yaml(canonical = "convergence.minRuns"),
        absence = grouped(convergence_section_default),
        validate = validate_convergence_min_runs,
        auto = forbidden,
        samples(
            yaml_valid = ["2"],
            yaml_invalid = ["bogus"],
        ),
    )]
    convergence_min_runs: Option<u32>;

    /// Convergence threshold (contract `Convergence.threshold`), nested under
    /// `convergence`. The resolved default is mode-dependent (0.10 for
    /// `ci_width`, 0.05 for `cv`/`distribution`) and is computed in the
    /// hand-written merge; the declared default function only feeds the
    /// generated-test machinery.
    #[option(
        cli(
            long = "convergence-threshold",
            help = "Relative convergence threshold for adaptive early-stop",
            heading = "Sweeps and Search",
            validate = validate_convergence_threshold_cli
        ),
        yaml(canonical = "convergence.threshold"),
        absence = grouped(convergence_section_default),
        validate = validate_convergence_threshold,
        auto = forbidden,
        samples(
            cli_valid = ["0.2"],
            cli_invalid = ["0", "1.5"],
            yaml_valid = ["0.2"],
            yaml_invalid = ["bogus"],
        ),
    )]
    convergence_threshold: Option<f64>;

    /// Summary statistic the convergence criterion evaluates (contract
    /// `Convergence.stat`), nested under `convergence`. A validated string,
    /// not an `enum_values` leaf: the rejection must name the dotted
    /// canonical key (`multiRun convergence stat … is not supported`), so
    /// the leaf keeps its string type and a hand-written closed-set
    /// validator. The `yaml_invalid` sample is a type error for the same
    /// reason as `convergence.metric`'s: the generated assertion requires
    /// the message to name the dotted canonical key.
    #[option(
        cli(
            long = "convergence-stat",
            help = "Summary statistic the convergence criterion evaluates (avg, min, max, sum, p1, p5, p10, p25, p50, p75, p90, p95, p99, std)",
            heading = "Sweeps and Search",
            validate = validate_convergence_stat_cli
        ),
        yaml(canonical = "convergence.stat"),
        absence = grouped(convergence_section_default),
        validate = validate_convergence_stat,
        auto = forbidden,
        samples(
            cli_valid = ["p99"],
            cli_invalid = ["bogus"],
            yaml_valid = ["avg"],
            yaml_invalid = ["1"],
        ),
    )]
    convergence_stat: Option<String>;

    /// Convergence criterion mode (contract `Convergence.mode`), nested
    /// under `convergence`: `ci_width`, `cv`, or `distribution`. A validated
    /// string like `convergence.stat`: the rejection must name the dotted
    /// canonical key, so the leaf keeps its string type and a hand-written
    /// closed-set validator. The resolved default is `ci_width`; the
    /// mode-dependent threshold default and the `ConvergenceSpec` variant
    /// selection stay in the hand-written merge.
    #[option(
        cli(
            long = "convergence-mode",
            help = "Convergence criterion for adaptive early-stop: ci_width, cv, or distribution",
            heading = "Sweeps and Search",
            validate = validate_convergence_mode_cli
        ),
        yaml(canonical = "convergence.mode"),
        absence = grouped(convergence_section_default),
        validate = validate_convergence_mode,
        auto = forbidden,
        samples(
            cli_valid = ["cv"],
            cli_invalid = ["bogus"],
            yaml_valid = ["distribution"],
            yaml_invalid = ["1"],
        ),
    )]
    convergence_mode: Option<String>;
}

/// Whether `key` is an accepted Config-v2 spelling of one of the multi-run
/// owner's *flat* canonical option declarations (`numRuns`,
/// `cooldownSeconds`, `confidenceLevel`, `disableWarmupAfterFirst`,
/// `setConsistentSeed`, `varySeedPerTrial`).
///
/// Drives the top-level key split in the two-stage decode at the document-root
/// `multiRun` boundary (`ConfigMultiRunCapture` in `crate::resolve::options::profile`): keyed off
/// the descriptor inventory, so it can never drift from the generated
/// fragment's serde surface. Nested `convergence` leaves are split separately
/// by [`is_canonical_convergence_yaml_key`].
pub fn is_canonical_yaml_key(key: &str) -> bool {
    MULTI_RUN_CANONICAL_OPTIONS.iter().any(|descriptor| {
        descriptor.yaml.is_some_and(|yaml| {
            !yaml.canonical.contains('.') && (yaml.canonical == key || yaml.aliases.contains(&key))
        })
    })
}

/// Accepted Config-v2 spellings of this owner's canonical options, for the
/// `multiRun` unknown-key display hint (see
/// [`super::canonical_yaml_spellings_of`]).
pub fn canonical_yaml_spellings() -> Vec<&'static str> {
    super::canonical_yaml_spellings_of(MULTI_RUN_CANONICAL_OPTIONS)
}

/// Whether `key` is an accepted Config-v2 spelling of one of the multi-run
/// owner's nested `convergence.*` canonical option declarations (the leaf
/// segment only: `metric`, `minRuns`, `threshold`, `stat`, `mode`).
///
/// Drives the recursive convergence-section split in the two-stage decode:
/// the descriptor inventory stores the dotted canonical key
/// (`convergence.metric`), so this compares the leaf segment after the `.`.
pub fn is_canonical_convergence_yaml_key(key: &str) -> bool {
    MULTI_RUN_CANONICAL_OPTIONS.iter().any(|descriptor| {
        descriptor.yaml.is_some_and(|yaml| {
            yaml.canonical
                .strip_prefix("convergence.")
                .is_some_and(|leaf| leaf == key)
        })
    })
}

/// Canonical default owner for the trial count: the resolved default the
/// merge materializes on omission (one trial). The multiRun synthetic
/// document carries the resolved `MultiRunConfig`, so the omission test
/// asserts this resolved value; the YAML apply itself leaves omission as
/// `None` for the merge to resolve. Referenced only by the generated
/// omission tests.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_multi_run_num_runs() -> Option<u32> {
    Some(1)
}

/// Canonical default owner for the inter-trial cooldown: the resolved default
/// the merge materializes on omission (0 seconds). Referenced only by the
/// generated omission tests.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_multi_run_cooldown_seconds() -> Option<f64> {
    Some(0.0)
}

/// Canonical default owner for the convergence confidence level: the resolved
/// default the merge materializes on omission (0.95). Referenced only by the
/// generated omission tests.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_multi_run_confidence_level() -> Option<f64> {
    Some(0.95)
}

/// Canonical default owner for the post-first-run warmup skip: the resolved
/// default the merge materializes on omission (true). Referenced only by the
/// generated omission tests.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_multi_run_disable_warmup_after_first() -> bool {
    true
}

/// Canonical default owner for the consistent-seed policy: the resolved
/// default the merge materializes on omission (true). Referenced only by the
/// generated omission tests.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_multi_run_set_consistent_seed() -> bool {
    true
}

/// Canonical default owner for the per-trial seed variation: the resolved
/// default the merge materializes on omission (false). Referenced only by
/// the generated omission tests.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn default_multi_run_vary_seed_per_trial() -> bool {
    false
}

/// Parse a convergence statistic name into the typed [`SummaryStat`].
///
/// The oracle resolves its own seven names case- and separator-insensitively
/// (`CaseInsensitiveStrEnum._missing_`), and the Config-v2 schema's
/// `$defs.ConvergenceStat` declares exactly that set, so those decode through
/// the normalized token. The extra statistics native profile exposes on top
/// (`sum`, `p1`, `p5`, `p10`, `p25`, `p75`, `std`) are neither oracle
/// vocabulary nor schema members; they keep their exact spelling instead of
/// also becoming case-insensitive, so the lax grammar never reaches past the
/// declared contract.
pub fn parse_convergence_stat(
    value: &str,
) -> Option<aiperf_core::model::report::aggregate_output::SummaryStat> {
    use aiperf_core::model::report::aggregate_output::SummaryStat;

    Some(match normalize_ident(value).as_str() {
        "avg" => SummaryStat::Avg,
        "min" => SummaryStat::Min,
        "max" => SummaryStat::Max,
        "p50" => SummaryStat::P50,
        "p90" => SummaryStat::P90,
        "p95" => SummaryStat::P95,
        "p99" => SummaryStat::P99,
        _ => match value {
            "sum" => SummaryStat::Sum,
            "p1" => SummaryStat::P1,
            "p5" => SummaryStat::P5,
            "p10" => SummaryStat::P10,
            "p25" => SummaryStat::P25,
            "p75" => SummaryStat::P75,
            "std" => SummaryStat::Std,
            _ => return None,
        },
    })
}

/// Canonical validator for the convergence statistic: the hand-owned
/// `ConfigMultiRunRegular::validate` closed-set check verbatim, naming the
/// dotted canonical key.
fn validate_convergence_stat(value: &Option<String>) -> anyhow::Result<()> {
    if let Some(stat) = value {
        anyhow::ensure!(
            parse_convergence_stat(stat).is_some(),
            "multiRun convergence stat {stat:?} is not supported"
        );
    }
    Ok(())
}

/// CLI-side validator for the convergence statistic, naming the flag.
fn validate_convergence_stat_cli(value: &Option<String>) -> anyhow::Result<()> {
    if let Some(stat) = value {
        anyhow::ensure!(
            parse_convergence_stat(stat).is_some(),
            "--convergence-stat is not supported"
        );
    }
    Ok(())
}

/// Canonical validator for the convergence mode: the hand-owned
/// `ConfigMultiRunRegular::validate` closed-set check, naming the dotted
/// canonical key. The verbatim hand substring (`multiRun convergence mode
/// must be ci_width, cv, or distribution`, pinned by
/// `config_v2_multi_run_rejects_out_of_range_fields`) is preserved and the
/// rejected value appended (`(got {mode:?})`) so the generated
/// `auto = forbidden` test — which bakes the reserved value and requires the
/// failure to echo it — observes the rejection.
fn validate_convergence_mode(value: &Option<String>) -> anyhow::Result<()> {
    if let Some(mode) = value {
        anyhow::ensure!(
            matches!(
                normalize_ident(mode).as_str(),
                "ci_width" | "cv" | "distribution"
            ),
            "multiRun convergence mode must be ci_width, cv, or distribution (got {mode:?})"
        );
    }
    Ok(())
}

/// CLI-side validator for the convergence mode, naming the flag.
fn validate_convergence_mode_cli(value: &Option<String>) -> anyhow::Result<()> {
    if let Some(mode) = value {
        anyhow::ensure!(
            matches!(
                normalize_ident(mode).as_str(),
                "ci_width" | "cv" | "distribution"
            ),
            "--convergence-mode must be ci_width, cv, or distribution"
        );
    }
    Ok(())
}

/// Shared canonical validator for options whose authored grammar carries no
/// constraint beyond each surface's own type decode: every value of the
/// declared type is accepted as authored.
fn accept_any_authored_value<T>(_: &T) -> anyhow::Result<()> {
    Ok(())
}

/// Grouped cross-field policy for the `convergence` section: a present
/// section materializes this default before any authored leaf applies, so
/// `convergence: {}` authors the section default. The convergence leaves are
/// all `Option` with no independent default, so the section default is the
/// empty partial (every leaf `None`); the hand-written finalizer then fails
/// closed on the absent required `metric`.
///
/// This is the descriptor-level policy record: the generated grouped apply
/// materializes the section with `Default::default()` and the descriptor
/// stores this function's name; the macro's `let _ = #policy` existence check
/// references it (so it is not dead code), but unlike the metrics owner's
/// `steady_state_section_default` (called by the hand-written plan code) no
/// production code calls it — multiRun has no wire materialize step.
pub(crate) fn convergence_section_default()
-> crate::resolve::options::canonical_plan::PartialConvergence {
    crate::resolve::options::canonical_plan::PartialConvergence::default()
}

/// Canonical validator for the trial count: the range rule the hand-written
/// `ConfigMultiRun::validate` ensured, verbatim.
fn validate_multi_run_num_runs(value: &Option<u32>) -> anyhow::Result<()> {
    if let Some(num_runs) = value {
        anyhow::ensure!(
            (1..=10).contains(num_runs),
            "multiRun numRuns must be between 1 and 10"
        );
    }
    Ok(())
}

/// CLI-side validator for the trial count, naming the flag.
fn validate_multi_run_num_runs_cli(value: &Option<u32>) -> anyhow::Result<()> {
    if let Some(num_runs) = value {
        anyhow::ensure!(
            (1..=10).contains(num_runs),
            "--num-profile-runs must be between 1 and 10"
        );
    }
    Ok(())
}

/// Canonical validator for the inter-trial cooldown: finite and within
/// 0..=86400, verbatim.
fn validate_multi_run_cooldown_seconds(value: &Option<f64>) -> anyhow::Result<()> {
    if let Some(cooldown_seconds) = value {
        anyhow::ensure!(
            cooldown_seconds.is_finite() && (0.0..=86_400.0).contains(cooldown_seconds),
            "multiRun.cooldownSeconds must be finite and between 0 and 86400 (got {cooldown_seconds:?})"
        );
    }
    Ok(())
}

/// CLI-side validator for the inter-trial cooldown: the hand-written ensure
/// verbatim, naming the flag. The interval containment rejects NaN and
/// infinite spellings without a separate `is_finite` arm, matching the
/// hand-written range check.
fn validate_multi_run_cooldown_seconds_cli(value: &Option<f64>) -> anyhow::Result<()> {
    if let Some(cooldown_seconds) = value {
        anyhow::ensure!(
            (0.0..=86_400.0).contains(cooldown_seconds),
            "--profile-run-cooldown-seconds must be between 0 and 86400 (got {cooldown_seconds:?})"
        );
    }
    Ok(())
}

/// Canonical validator for the convergence confidence level: finite and
/// strictly between 0 and 1, verbatim.
fn validate_multi_run_confidence_level(value: &Option<f64>) -> anyhow::Result<()> {
    if let Some(confidence_level) = value {
        anyhow::ensure!(
            confidence_level.is_finite() && *confidence_level > 0.0 && *confidence_level < 1.0,
            "multiRun confidenceLevel must be strictly between 0 and 1"
        );
    }
    Ok(())
}

/// CLI-side validator for the convergence confidence level, naming the flag.
fn validate_multi_run_confidence_level_cli(value: &Option<f64>) -> anyhow::Result<()> {
    if let Some(confidence_level) = value {
        anyhow::ensure!(
            confidence_level.is_finite() && *confidence_level > 0.0 && *confidence_level < 1.0,
            "--confidence-level must be strictly between 0 and 1"
        );
    }
    Ok(())
}

/// Canonical validator for the convergence metric name: non-empty, with
/// `auto` reserved (the grammar has no automatic metric detection). The
/// non-empty message is the established wording; the `auto` reservation is a
/// deliberate narrowing: `auto` names no observed metric and would silently
/// never converge.
fn validate_convergence_metric(value: &Option<String>) -> anyhow::Result<()> {
    if let Some(metric) = value {
        anyhow::ensure!(
            !metric.is_empty(),
            "multiRun convergence metric must not be empty"
        );
        anyhow::ensure!(
            metric != "auto",
            "multiRun convergence metric does not support automatic detection"
        );
    }
    Ok(())
}

/// CLI-side validator for the convergence metric name, naming the flag.
fn validate_convergence_metric_cli(value: &Option<String>) -> anyhow::Result<()> {
    if let Some(metric) = value {
        anyhow::ensure!(!metric.is_empty(), "--convergence-metric must not be empty");
        anyhow::ensure!(
            metric != "auto",
            "--convergence-metric does not support automatic detection"
        );
    }
    Ok(())
}

/// Canonical validator for the convergence minimum trial count: at least 2,
/// verbatim.
fn validate_convergence_min_runs(value: &Option<u32>) -> anyhow::Result<()> {
    if let Some(min_runs) = value {
        anyhow::ensure!(
            *min_runs >= 2,
            "multiRun convergence minRuns must be at least 2"
        );
    }
    Ok(())
}

/// Canonical validator for the convergence threshold: finite and strictly
/// between 0 and 1, verbatim.
fn validate_convergence_threshold(value: &Option<f64>) -> anyhow::Result<()> {
    if let Some(threshold) = value {
        anyhow::ensure!(
            threshold.is_finite() && *threshold > 0.0 && *threshold < 1.0,
            "multiRun convergence threshold must be strictly between 0 and 1"
        );
    }
    Ok(())
}

/// CLI-side validator for the convergence threshold, naming the flag.
fn validate_convergence_threshold_cli(value: &Option<f64>) -> anyhow::Result<()> {
    if let Some(threshold) = value {
        anyhow::ensure!(
            threshold.is_finite() && *threshold > 0.0 && *threshold < 1.0,
            "--convergence-threshold must be strictly between 0 and 1"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use aiperf_core::model::report::aggregate_output::SummaryStat;

    use super::{
        parse_convergence_stat, validate_convergence_mode, validate_convergence_mode_cli,
        validate_convergence_stat, validate_convergence_stat_cli,
    };

    #[test]
    fn convergence_stat_decodes_oracle_case_insensitively() {
        assert_eq!(parse_convergence_stat("AVG"), Some(SummaryStat::Avg));
        assert_eq!(parse_convergence_stat("Avg"), Some(SummaryStat::Avg));
        assert_eq!(parse_convergence_stat("P50"), Some(SummaryStat::P50));
    }

    #[test]
    fn convergence_stat_keeps_the_documented_native_extension() {
        for stat in ["sum", "p1", "p5", "p10", "p25", "p75", "std"] {
            assert!(
                parse_convergence_stat(stat).is_some(),
                "native profile statistic {stat} must remain accepted"
            );
        }
    }

    #[test]
    fn native_only_statistics_keep_their_exact_spelling() {
        // The lax grammar stops at the Config-v2 schema's declared set; a
        // native extension is not oracle vocabulary, so it does not inherit
        // case folding.
        for stat in ["SUM", "Std", "P1", "P25"] {
            assert_eq!(
                parse_convergence_stat(stat),
                None,
                "{stat} is not a declared convergence statistic"
            );
        }
    }

    #[test]
    fn convergence_validators_accept_normalized_oracle_spellings() {
        for stat in ["AVG", "P50"] {
            let value = Some(stat.to_owned());
            assert!(
                validate_convergence_stat(&value).is_ok(),
                "YAML stat {stat}"
            );
            assert!(
                validate_convergence_stat_cli(&value).is_ok(),
                "CLI stat {stat}"
            );
        }
        for mode in ["CV", "CI-WIDTH", "Distribution"] {
            let value = Some(mode.to_owned());
            assert!(
                validate_convergence_mode(&value).is_ok(),
                "YAML mode {mode}"
            );
            assert!(
                validate_convergence_mode_cli(&value).is_ok(),
                "CLI mode {mode}"
            );
        }
    }
}
