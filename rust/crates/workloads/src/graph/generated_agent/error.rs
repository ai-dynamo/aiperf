// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The planner's error type.
//!
//! Every variant names the field or limit that failed, because the profile is
//! untrusted input and a refusal has to tell the operator which value to fix.
//! No production path in this crate uses `unwrap` or `expect`.

/// A planner failure.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The profile is not valid TOML, or violated the strict schema.
    ///
    /// The schema denies unknown fields, so this also covers a misspelled
    /// key.
    #[error("invalid generated-agent profile: {message}")]
    Decode {
        /// The decoder's own message, naming the offending key or line.
        message: String,
    },

    /// The profile declares a schema version this source does not accept.
    #[error("{message}")]
    SchemaVersion {
        /// The full refusal.
        message: String,
    },

    /// A field's value is outside its permitted range or shape.
    #[error("invalid `{field}`: {message}")]
    Field {
        /// Dotted field path, for example `load.concurrent_sessions`.
        field: String,
        /// What is wrong with it.
        message: String,
    },

    /// An authored value exceeds an AIPerf cap.
    ///
    /// The oracle only requires these values to be positive; AIPerf caps them
    /// for memory safety, so a hostile profile cannot plan an unbounded tree or
    /// make the planner allocate before it can refuse. This is an accepted
    /// difference from the oracle.
    #[error("`{limit}` is {declared}, above the AIPerf cap of {cap}")]
    Limit {
        /// The limit's name as the profile spells it.
        limit: String,
        /// AIPerf's cap.
        cap: u64,
        /// What the profile asked for.
        declared: u64,
    },

    /// One of the planner's `AIPERF_GENERATED_AGENT_*` limit overrides could not
    /// be read.
    ///
    /// The overrides are the operator's own instruction, not untrusted input, so
    /// a malformed one is refused rather than quietly replaced by the default: a
    /// limit the operator believes they raised and did not is worse than a
    /// refusal. See [`crate::graph::generated_agent::limits`].
    ///
    /// The variable name is a code-owned constant and stays a separate field so
    /// a structured consumer — the graph commands' JSON error envelope — can
    /// name the variable without parsing it out of the rendered text.
    #[error("{var} rejected: {message}")]
    Environment {
        /// The override's variable name.
        var: &'static str,
        /// What was wrong with its value, without the variable name.
        message: String,
    },

    /// The plan exceeded a resource bound while being built.
    #[error("plan exceeded {bound} limit of {limit} at {reached}")]
    PlanBound {
        /// The bound's name.
        bound: String,
        /// The bound's value.
        limit: u64,
        /// Where the planner was when it stopped.
        reached: String,
    },

    /// The load has no finite tree count, so the plan cannot be built eagerly.
    ///
    /// The eager planner plans every tree up front, which needs
    /// `load.num_sessions` or an arrival schedule. A duration-bounded stream has no finite count until
    /// it executes, so it cannot be planned or exported eagerly.
    #[error("the load has no finite tree count: {message}")]
    UnboundedLoad {
        /// What the profile must set instead.
        message: String,
    },

    /// An internal planner invariant was violated while building a tree.
    ///
    /// The oracle reports these with `anyhow`; they are never reachable from a
    /// profile that resolves, so a violation is a planner defect rather than a
    /// profile refusal.
    #[error("generated plan invariant violated: {message}")]
    Invariant {
        /// Which invariant failed.
        message: String,
    },

    /// The token alphabet could not be built from the tokenizer metadata.
    #[error("cannot build the token alphabet: {message}")]
    TokenAlphabet {
        /// Why the alphabet is unusable.
        message: String,
    },

    /// A block label has no distinct codeword in the alphabet.
    #[error("the token alphabet cannot encode every block label: {message}")]
    Codeword {
        /// The capacity failure.
        message: String,
    },

    /// A request could not be synthesized into exact token IDs.
    #[error("cannot synthesize exact token IDs: {message}")]
    TokenSynthesis {
        /// Why the request could not be synthesized.
        message: String,
    },

    /// The requests' session lineage cannot be rendered as harness headers.
    ///
    /// Claude Code names each request's tree root, so a lineage that is
    /// incomplete, contradictory or cyclic is refused instead of guessed. The
    /// message is the oracle's, including its guidance to include the complete
    /// session tree or use the Codex dialect.
    #[error("{message}")]
    HarnessLineage {
        /// The refusal, naming the session and the ancestor at fault.
        message: String,
    },
}

/// The planner's result type.
pub type Result<T> = std::result::Result<T, Error>;

/// An environment read is reported as [`Error::Environment`], keeping the
/// variable name and the detail [`aiperf_core::env::EnvError`] carries as separate
/// fields; the rendered text is [`aiperf_core::env::EnvError`]'s own.
///
/// The variant holds the parts rather than the `EnvError` so that
/// [`crate::graph::generated_agent::limits`] can cache the failure in its `OnceLock`: `EnvError` is not
/// `Clone`, and every call to the cached accessor has to report the same
/// refusal.
impl From<aiperf_core::env::EnvError> for Error {
    fn from(error: aiperf_core::env::EnvError) -> Self {
        Self::Environment {
            var: error.var(),
            message: error.message().to_owned(),
        }
    }
}
