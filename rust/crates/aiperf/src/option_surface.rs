// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Option-surface support for the command host.
//!
//! The option surface is defined once: every CLI flag by its canonical
//! option declaration ([`declared_options`]), every Config v2 key by its
//! decoder. The decode registry those decoders register into — the
//! `CONFIG_DECODE_STRUCTS` slice and the accepted-key tree walk — is owned by
//! `aiperf_workloads::resolve::options`, so this module keeps only the command-host half: the
//! declared option inventory and the leaf command surfaces the host assembles.
//!
//! Authoring metadata only: no runtime hot-path reads, and no public API
//! surface beyond what its consumers read.

/// Every canonical option declaration: the single definition of each CLI
/// flag and of each declared Config v2 option.
#[doc(hidden)]
pub fn declared_options()
-> Vec<aiperf_core::config::authoring::descriptor::CanonicalOptionDescriptor> {
    aiperf_workloads::resolve::options::canonical_options::canonical_option_inventory().to_vec()
}

/// Every declared `kube`/`config` leaf surface with its invocation path.
#[doc(hidden)]
pub fn declared_leaf_commands() -> Vec<(&'static str, clap::Command)> {
    crate::canonical_options::command_leaf_surfaces()
}

/// The `kube profile` / `kube generate` owner's declarations (layered over
/// the profile surface).
#[cfg(feature = "kube")]
#[doc(hidden)]
pub fn declared_kube_options()
-> &'static [aiperf_core::config::authoring::descriptor::CanonicalOptionDescriptor] {
    crate::canonical_options::kube::KUBE_CANONICAL_OPTIONS
}
