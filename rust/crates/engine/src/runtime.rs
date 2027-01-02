// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AIPerf load-generation runtime.
//!
//! The crate composes endpoint, transport, scheduling, workload, reporting,
//! accuracy, and extension subsystems for the `aiperf` binary.

pub mod accuracy_selection;
pub mod application;
pub mod asr_audio;
pub mod coordinator;
pub mod execute;
pub mod execution_factories;
pub mod extensions;
#[cfg(test)]
use aiperf_test_support::isolation as test_isolation;

// The engine library's unit-test build installs one allocation-accounting
// allocator for every module (`crate::request`), which forwards each
// allocation to `aiperf_core::host_probe::allocation_probe` exactly as the
// runtime package's own copy did; a second `#[global_allocator]` cannot link.

pub mod online_execution;
pub mod registry_validation;
pub mod report;
#[cfg(feature = "streaming")]
pub mod streaming_execution;
#[cfg(test)]
mod workers_characterization;

#[cfg(any(test, feature = "test-util"))]
#[expect(
    clippy::expect_used,
    reason = "panic-lint ratchet: test-util module under cfg(any(test, ...)), which clippy does not treat as test code"
)]
pub mod graph_cycle_fixtures;
pub mod registry;

/// Link anchor for the registrations this crate declares into its own slices.
///
/// A `linkme` entry is kept only when its crate is linked, so a composition
/// root calls this once to pin every registration bundle the runtime owns: the
/// transports in [`registry`], the online workloads in [`online_execution`]
/// and, with `streaming`, the `shadow_replay` workload in
/// `streaming_execution`. Crates that declare into these slices (the native
/// workloads in `aiperf-cli`'s `host` module, the hooks in `crate::distributed`) are
/// linked through their own bundles.
#[inline(never)]
pub fn link() {
    std::hint::black_box(extensions::BuiltinTransports::apply as fn(_) -> _);
    std::hint::black_box(extensions::BuiltinOnlineWorkloads::apply as fn(_, _) -> _);
    #[cfg(feature = "streaming")]
    std::hint::black_box(extensions::BuiltinStreamingWorkloads::apply as fn(_, _) -> _);
}
