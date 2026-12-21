// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Generated option descriptors: the declared surfaces and policies of one
//! canonical option, emitted by `canonical_options!` and inventoried by the
//! declaring crate.

/// CLI surface participation of one canonical option.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CanonicalCliSurface {
    /// Long flag spelling without the leading `--`.
    pub long: &'static str,
    /// Negated long spelling without leading `--`, when declared.
    pub negation: Option<&'static str>,
    /// Help text rendered for the flag.
    pub help: &'static str,
    /// Further accepted spellings: visible aliases and the negation flag.
    pub aliases: &'static [&'static str],
    /// The list-item selector a list owner's surface targets (`@profiling`,
    /// `@warmup`); `None` for a non-list owner and for the dataset owner's
    /// single-item `only` surface.
    pub selector: Option<&'static str>,
    /// The complete command-line argument this surface declares: id,
    /// heading, display order, short, value name, visibility, relations
    /// and value grammar.
    pub arg: super::cli::CliArg,
}

/// Config-v2 YAML surface participation of one canonical option.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CanonicalYamlSurface {
    /// Canonical YAML key; the only spelling ever serialized.
    pub canonical: &'static str,
    /// Additional accepted input-only spellings.
    pub aliases: &'static [&'static str],
}

/// Environment-variable surface of one canonical option: the variable
/// overlays the option between the YAML and CLI layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CanonicalEnvSurface {
    /// The `AIPERF_*` variable name.
    pub var: &'static str,
    /// Short type description for generated documentation.
    pub type_hint: &'static str,
    /// Whether the variable configures only the process that resolves the
    /// run from its own environment (never a Kubernetes run).
    pub host_local: bool,
}

/// What an option's absence from every participating source means.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CanonicalAbsencePolicy {
    /// The option must be authored; omission is an error.
    Required,
    /// Omission materializes the named canonical default function's value.
    Default(&'static str),
    /// Omission is resolved by the named grouped cross-field canonical policy.
    Grouped(&'static str),
    /// Omission is derived by the named function from the owner's other
    /// materialized fields.
    Derived(&'static str),
}

/// The one named `Auto` policy of a canonical option.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CanonicalAutoPolicy {
    /// No source may construct provenance `Auto`.
    Forbidden,
    /// `Auto` is permitted and resolved by the named typed native detector.
    Detect(&'static str),
    /// The authored type owns an explicit literal `auto` value and does not
    /// use provenance `Auto`.
    Literal,
}

/// The generated descriptor for one canonical option.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CanonicalOptionDescriptor {
    /// Declared `OptionPath` pattern (`benchmark.endpoint.timeout_seconds`,
    /// `benchmark.phases[].requests`); see [`crate::config::authoring::path`].
    pub path: &'static str,
    /// Partial canonical owner (for example `endpoint`).
    pub owner: &'static str,
    /// Owner-local Rust field name.
    pub field: &'static str,
    /// Resolved Rust value type.
    pub rust_type: &'static str,
    /// CLI surface participation, when the option authors one.
    pub cli: Option<CanonicalCliSurface>,
    /// Further CLI surfaces of the same option (a list owner's per-selector
    /// spellings, such as `--warmup-request-count` beside `--request-count`).
    pub cli_more: &'static [CanonicalCliSurface],
    /// Config-v2 YAML surface participation, when the option authors one.
    pub yaml: Option<CanonicalYamlSurface>,
    /// Environment-variable surface, when the option declares one.
    pub env: Option<CanonicalEnvSurface>,
    /// Absence policy.
    pub absence: CanonicalAbsencePolicy,
    /// Named canonical validation function.
    pub validate: &'static str,
    /// `Auto` policy.
    pub auto: CanonicalAutoPolicy,
    /// Named stored-form transform function, when declared (`transform = fn`;
    /// applied after validation at every store/pack site).
    pub transform: Option<&'static str>,
    /// Dotted path below `run.cfg` where the generated apply stores the
    /// authored value unchanged (`endpoint.timeout_seconds`), when it has
    /// one: `None` for derived, folded, transformed, list-item, and
    /// run-level options, whose stored form is not the authored value.
    pub wire: Option<&'static str>,
    /// Why the declaration cannot use the generated run-provenance harness;
    /// `None` means that harness covers this option.
    pub provenance_test_exclusion: Option<&'static str>,
    /// Why the declaration cannot use the generated Config v2 sweep harness;
    /// `None` means that harness covers this option.
    pub sweep_test_exclusion: Option<&'static str>,
    /// Why the generated omission harness asserts compile-success only (or
    /// does not run) for this option; `None` means the omission harness
    /// asserts the declared default materializes on the wire.
    pub omission_test_exclusion: Option<&'static str>,
    /// Why the declaration cannot use the generated `auto`-rejection harness;
    /// `None` means that harness covers this option.
    pub auto_test_exclusion: Option<&'static str>,
    /// Why the declaration cannot use the generated Config-v2 overlay
    /// routing harness (the flag driven above a Config-v2 base); `None`
    /// means that harness covers this option.
    pub routing_test_exclusion: Option<&'static str>,
    /// Which surface the option belongs to.
    pub surface: CanonicalSurface,
}

/// The surface class of one declared option.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CanonicalSurface {
    /// Authors the run: writes the partial model through typed operations.
    Public,
    /// Selects process or presentation behavior and never enters the plan.
    FrontendOnly,
    /// Expands into coordinates over the named `OptionPath` patterns before
    /// the operation stack runs; never writes the partial model directly.
    Generator {
        /// Paths (or path prefixes) the generator binds.
        expands_to: &'static [&'static str],
    },
}
