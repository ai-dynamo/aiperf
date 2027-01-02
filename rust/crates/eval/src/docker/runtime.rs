// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Concrete Docker runtime machinery extracted from the neutral contracts
//! owner: phase-environment resolution over the Docker provider and the
//! trial materialization roots and bind-source classification.
//!
//! The `DockerRuntime`/`DockerComposeRuntime` traits and their request/response
//! value closure live in `crate::execution::contracts`; this module holds only
//! the implementation helpers that no neutral consumer needs.

pub mod environment;
pub mod material_root;

pub use environment::{DockerEnvironment, resolve_environment, resolve_phase_environment};
pub use material_root::daemon_bind_source_is;
pub use material_root::{
    MATERIAL_ROOT_ENV, classify_invisible_bind_source, daemon_bind_source_host_path,
    material_root_override, trial_tempdir, trial_tempdir_in,
};
