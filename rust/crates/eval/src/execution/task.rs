// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bound eval tasks: the typed split between what an agent may see and what
//! only the verifier may read.
//!
//! [`harbor::BoundHarborTask`] binds Harbor lock members, [`local`] ordinary
//! local and pinned-Git packages, and [`openlab`] Open Lab overlay tasks.
//! [`image`] owns the image a bound task's trials run, and [`binding`] the
//! keyless external-agent model binding a task admits.

pub mod binding;
pub mod environment;
pub mod harbor;
pub mod image;
pub mod local;
pub mod openlab;
pub mod policy;
pub mod selection;
pub mod source_identity;
pub mod timing;

// Internal aliases of the run config and the contracts surface for this
// crate's `crate::execution::` paths; consumers import the owning crates directly.
pub(crate) use crate::capture::run_config;
pub(crate) use aiperf_core::digest::artifact_digest::ArtifactDigest;
