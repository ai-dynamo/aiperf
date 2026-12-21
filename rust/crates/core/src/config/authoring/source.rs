// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The source of one authoring operation: the layer it was authored in and
//! the spelling the user wrote.
//!
//! Every source (Config v2 YAML, environment, CLI, static sweep coordinate,
//! trial identity, adaptive suggestion) decodes into typed operations that
//! carry an [`OpSource`]. The plan replays operations layer by layer, low to
//! high precedence, so a later layer's `Explicit` replaces an earlier one's;
//! provenance and diagnostics read the recorded spelling.

use std::fmt;

/// The layer an operation was authored in, ordered low to high precedence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Layer {
    /// A Config v2 document (`--config`, a Kubernetes CR, `config validate`).
    Yaml,
    /// An `AIPERF_*` environment variable declared by an option's `env(...)`.
    Env,
    /// A command-line flag.
    Cli,
    /// A static sweep coordinate, variant, or recipe binding.
    StaticCoordinate,
    /// Per-trial identity (trial index, seed, artifact directory, warmup removal).
    TrialIdentity,
    /// An adaptive search suggestion.
    Adaptive,
}

impl Layer {
    /// Lowercase layer name used in diagnostics and `--show-env`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Yaml => "yaml",
            Self::Env => "env",
            Self::Cli => "cli",
            Self::StaticCoordinate => "static_coordinate",
            Self::TrialIdentity => "trial_identity",
            Self::Adaptive => "adaptive",
        }
    }
}

impl fmt::Display for Layer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// How the user spelled an operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Spelling {
    /// A command-line flag, with its leading `--` (`--request-count`).
    Flag(&'static str),
    /// A Config v2 key path as authored (`benchmark.endpoint.timeout`); an
    /// operation several document keys author together lists each, `, `
    /// separated (`benchmark.warmup, benchmark.profiling`).
    Key(String),
    /// An environment variable name.
    Env(&'static str),
    /// A sweep, variant, recipe, or adaptive parameter path.
    Coordinate(String),
    /// No user spelling: a value the compiler derives (a scenario default, a
    /// trial seed); the label names the derivation.
    Derived(&'static str),
}

impl Spelling {
    /// Whether the user wrote this operation (every spelling but `Derived`).
    pub fn is_authored(&self) -> bool {
        !matches!(self, Self::Derived(_))
    }
}

impl fmt::Display for Spelling {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Flag(flag) | Self::Env(flag) | Self::Derived(flag) => formatter.write_str(flag),
            Self::Key(path) | Self::Coordinate(path) => formatter.write_str(path),
        }
    }
}

/// The source of one operation: its layer and authored spelling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpSource {
    /// The precedence layer the operation replays in.
    pub layer: Layer,
    /// The spelling the user wrote, or the derivation label.
    pub spelling: Spelling,
}

impl OpSource {
    /// A command-line flag operation.
    pub fn flag(flag: &'static str) -> Self {
        Self {
            layer: Layer::Cli,
            spelling: Spelling::Flag(flag),
        }
    }

    /// An environment-variable operation.
    pub fn env(var: &'static str) -> Self {
        Self {
            layer: Layer::Env,
            spelling: Spelling::Env(var),
        }
    }

    /// A Config v2 document operation at `key`.
    pub fn key(key: impl Into<String>) -> Self {
        Self {
            layer: Layer::Yaml,
            spelling: Spelling::Key(key.into()),
        }
    }

    /// A value the compiler derives in `layer`, labelled `label`.
    pub fn derived(layer: Layer, label: &'static str) -> Self {
        Self {
            layer,
            spelling: Spelling::Derived(label),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layers_order_low_to_high_precedence() {
        let order = [
            Layer::Yaml,
            Layer::Env,
            Layer::Cli,
            Layer::StaticCoordinate,
            Layer::TrialIdentity,
            Layer::Adaptive,
        ];
        assert!(order.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn only_derived_spellings_are_unauthored() {
        assert!(OpSource::flag("--request-count").spelling.is_authored());
        assert!(OpSource::env("AIPERF_X").spelling.is_authored());
        assert!(OpSource::key("benchmark.model").spelling.is_authored());
        assert!(
            !OpSource::derived(Layer::Cli, "scenario default")
                .spelling
                .is_authored()
        );
    }
}
