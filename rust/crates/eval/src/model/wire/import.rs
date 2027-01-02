// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Harbor import value vocabulary: the import failure type, executable and
//! metadata dataset locks with their members and metric configuration, the
//! parsed Git transport value, and Harbor's default task-name derivation.
//! Acquisition, resolution and materialization behavior stays in
//! `aiperf-eval-execution`.
//!
//! Temporary model-tier host pending the planned `eval-model` fold.

pub mod dataset;
mod harbor;
pub mod registry;
pub mod source_name;
pub mod source_transport;

pub use dataset::{
    HarborDatasetLockV1, HarborDatasetMemberV1, HarborDatasetSelection, HarborDatasetSourceLimits,
};
pub use harbor::HarborImportError;
pub use registry::{
    HarborDatasetMetadataLockV1, HarborMetricConfig, HarborMetricType, HarborRegistryLockError,
    HarborRegistryMember,
};
