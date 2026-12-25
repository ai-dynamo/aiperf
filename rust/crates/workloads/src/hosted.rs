// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The AISim seam: deterministic workload execution an external simulator
//! (AISim) drives under its own virtual clock.
//!
//! The whole seam lives here — acquisition admission, preparation, the
//! `prepare`/`start`/`step`/`finish` loop over the virtual-time reactor
//! (`reactor`, which fires timers in arming order), the per-request
//! ledger and its digest, artifact and evidence writing, and the simulated-run
//! disclosure. Hosted lowering and scheduled/graph execution are owned by this
//! crate. The external host explicitly supplies the report-observer and
//! server-metrics accumulator factories exported by `aiperf-results` when it
//! starts a participant. `aiperf-workloads` has no production dependency on
//! either `aiperf-engine` or `aiperf-results`; no engine registry, installed
//! service or CLI link anchor participates in execution.
//!
//! [`value`] holds the seam's value types and [`ledger`] the canonical
//! reconciliation digest that AIPerf and AISim both compute. The wire format
//! of the digest is versioned by [`EMBED_CONTRACT_VERSION`]: changing it is a
//! contract change, not an implementation detail, because an embedder hashes
//! the same records independently and compares.

pub mod ledger;
pub(crate) mod plan;
pub mod value;

mod lifecycle;

// The seam's execution half. Its modules are private; the `test-util` feature
// opens them to cross-crate integration tests that compose native live-engine
// behavior with the workload-owned hosted reactor.
#[cfg(not(any(test, feature = "test-util")))]
mod agentic;
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod agentic;
#[cfg(not(any(test, feature = "test-util")))]
mod api;
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod api;
#[cfg(not(any(test, feature = "test-util")))]
mod binding;
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod binding;
#[cfg(not(any(test, feature = "test-util")))]
mod corpus;
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod corpus;
#[cfg(not(any(test, feature = "test-util")))]
mod credentials;
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod credentials;
#[cfg(not(any(test, feature = "test-util")))]
mod executor;
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod executor;
#[cfg(not(any(test, feature = "test-util")))]
mod graph_hosted;
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod graph_hosted;
#[cfg(not(any(test, feature = "test-util")))]
mod hints;
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod hints;
#[cfg(not(any(test, feature = "test-util")))]
mod load;
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod load;
#[cfg(not(any(test, feature = "test-util")))]
mod media;
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod media;
#[cfg(not(any(test, feature = "test-util")))]
mod preparation;
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod preparation;
#[cfg(not(any(test, feature = "test-util")))]
mod prompts;
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod prompts;
#[cfg(not(any(test, feature = "test-util")))]
mod reactor;
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod reactor;
#[cfg(not(any(test, feature = "test-util")))]
mod render;
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod render;
#[cfg(not(any(test, feature = "test-util")))]
mod scheduled;
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod scheduled;
#[cfg(not(any(test, feature = "test-util")))]
mod scrape;
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod scrape;
#[cfg(not(any(test, feature = "test-util")))]
mod server_metrics;
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod server_metrics;

#[cfg(test)]
mod reactor_tests;
#[cfg(test)]
mod tests;

pub use api::*;
pub use hints::HintAuthor;

pub use ledger::{DigestError, LedgerDigestBuilder};
pub use value::{
    EngineLedgerDigest, HostDisclosure, RequestId, SimDuration, SimInstant, TerminalStatus,
    disclosure_is_valid, is_printable_label,
};

/// The hosted contract version.
///
/// It is framed into the ledger digest, so a bump invalidates every golden
/// digest an embedder holds. AISim artifacts use the `aiperf-embed` contract
/// name as part of their external producer identity.
pub const EMBED_CONTRACT_VERSION: u32 = 1;

/// The producer name AIPerf writes on every hosted artifact beside its own
/// SIMULATED disclosure. An embedder matches on this literal, so it is part of
/// the contract rather than a label.
pub const HOSTED_PRODUCER: &str = "aiperf-embed";

/// The refusal a hosted caller raises for a selected dataset format that the
/// hosted boundary cannot serve because of its media. Two different reasons:
///
/// - `hf_asr` reads audio itself — local paths and remote URLs — and never
///   consults the caller's resolver, so a hosted resolver cannot stop those
///   reads. Refusing the format is the only refusal point.
/// - `mmvu` carries video, which the simulated `DirectRequest` does not support.
///   Its media is resolver-routed like any other, but no hosted execution can
///   consume it.
///
/// Either way the caller must refuse by the *selected* format name rather than
/// only by the authored one: an omitted `format` is structurally auto-detected,
/// and the registry normalizes names, so an authored spelling alone does not
/// name the loader that will run.
pub(crate) fn selected_format_media_refusal(format: &str) -> Option<EmbedError> {
    // The registry selects a loader from a normalized name, so `HF-ASR`
    // reaches the same loader as `hf_asr`. Normalize here, or an alias would
    // slip past a refusal that only recognizes the canonical spelling.
    let normalized = aiperf_core::registry::registry_id::normalize_ident(format);
    let (what, why) = match normalized.as_str() {
        "mmvu" => (
            "dataset format mmvu",
            "mmvu carries video input, which the simulated DirectRequest does not support",
        ),
        "hf_asr" => (
            "dataset format hf_asr",
            "an audio dataset needs audio input, which the simulated DirectRequest does not carry",
        ),
        _ => return None,
    };
    Some(EmbedError::Unsupported {
        what: what.into(),
        why: why.into(),
    })
}

// These bounds are checked even when the test harness is not built.
const _: fn() = || {
    fn prepared<T: Send + Sync + 'static>() {}
    fn output<T: Send>() {}
    prepared::<PreparedWorkload>();
    output::<StepOutput>();
};

// The mirror image of the bounds above: `HostedWorkload` must stay `!Send`
// (see its documentation for why). The probe resolves ambiguously — a compile
// error — exactly when `HostedWorkload: Send`, so a refactor that accidentally
// makes the type `Send` fails here instead of quietly widening the contract.
const _: fn() = || {
    trait AmbiguousIfSend<A> {
        fn probe() {}
    }
    impl<T: ?Sized> AmbiguousIfSend<()> for T {}
    impl<T: ?Sized + Send> AmbiguousIfSend<Invalid> for T {}
    struct Invalid;
    let _ = <HostedWorkload as AmbiguousIfSend<_>>::probe;
};

#[cfg(test)]
mod contract_tests {
    #[test]
    fn the_contract_version_and_producer_literals_are_pinned() {
        assert_eq!(super::EMBED_CONTRACT_VERSION, 1);
        assert_eq!(super::HOSTED_PRODUCER, "aiperf-embed");
    }
}
