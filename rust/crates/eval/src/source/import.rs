// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Native acquisition and normalization of Harbor-compatible task packages.
//! The lock, transport and import-error values live in
//! `crate::model::wire::import`; this module owns the acquisition, resolution
//! and materialization behavior over them.

mod acquire;
mod dataset;
mod harbor;
mod normalize;
mod registry;
mod source_acquisition;
mod source_snapshot;
mod source_transport;

pub use acquire::{HarborSource, NativeSourceAcquirer, SourceAcquirer, acquire_git_tree_with};
pub use dataset::{acquire_dataset_lock, reacquire_dataset_lock};
pub use harbor::{HarborImporter, ImportedTask};
pub use normalize::MaterializedSource;
pub use normalize::{
    HarborAdvisoryEnvironment, HarborTaskAuthor, HarborTaskPackage, HarborTaskProvenance,
};
pub use registry::{resolve_metadata_lock, resolve_metadata_lock_reference};
pub use source_acquisition::{HarborAcquiredSourceRecord, acquire_release_sources};
pub use source_snapshot::AcquiredSource;
pub use source_snapshot::acquire_source_tree;
pub use source_transport::{HarborGitCredentials, HarborRegistryResolution};
