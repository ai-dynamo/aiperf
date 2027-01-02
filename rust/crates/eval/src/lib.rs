// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Agent evaluation vocabulary, acquisition, execution, providers, and runs.

// The Docker task mechanism spawns its CLI through Tokio's `spawn_with`, which
// exists only under `tokio_unstable`. `rust/.cargo/config.toml` sets the cfg; a
// `RUSTFLAGS` environment variable replaces those flags rather than adding to
// them. Rustdoc passes are exempt because they read `RUSTDOCFLAGS` instead.
#[cfg(not(any(tokio_unstable, doc, doctest)))]
compile_error!(
    "aiperf-eval requires `--cfg tokio_unstable`. `rust/.cargo/config.toml` sets it, \
     but a RUSTFLAGS environment variable replaces those flags: include \
     `--cfg tokio_unstable` in RUSTFLAGS (for example \
     RUSTFLAGS=\"-D warnings --cfg tokio_unstable\")."
);

extern crate self as aiperf_eval;

pub mod capture;
pub mod docker;
pub mod execution;
pub mod kubernetes;
pub mod model;
pub mod oci;
pub mod runs;
pub mod source;
