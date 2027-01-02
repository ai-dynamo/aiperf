// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reserved in-container paths of the static command-proof authority mount.
//!
//! The Docker provider binds the authority at these paths, and artifact
//! collection refuses them as task artifacts.

/// Workspace-relative directory that shadows the authority source inside a task workspace.
pub const AUTHORITY_SOURCE_DIRECTORY: &str = ".aiperf-command-authority-source";
/// Absolute in-container mount point of the command authority.
pub const AUTHORITY_TARGET: &str = "/aiperf-command-authority";
