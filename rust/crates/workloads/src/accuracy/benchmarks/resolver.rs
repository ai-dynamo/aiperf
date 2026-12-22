// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dataset resolver trait — maps a benchmark name to a concrete [`DatasetSource`].
//!
//! The native benchmark implementations consume a [`DatasetSource`] (split ->
//! rows); a resolver maps a benchmark name to the concrete source (a live
//! Hugging Face fetch, a local cache, or in-memory fixtures for tests).
//!
//! Resolution is async so a networked resolver can fetch and fully materialize
//! rows inside the evaluator's async `load` and hand back an eager in-memory
//! source, keeping the benchmarks' synchronous `load_rows` contract.

use async_trait::async_trait;

use crate::accuracy::benchmarks::{AccuracyError, DatasetSource};

/// Immutable source identity returned with resolved benchmark rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatasetIdentity {
    /// Hugging Face dataset repository.
    pub repository: String,
    /// Optional dataset subset/configuration selected by the canonical worker.
    pub subset: Option<String>,
    /// Immutable Hugging Face commit used to resolve the rows.
    pub revision: String,
    /// Splits that contribute evaluated problems, excluding demonstration-only splits.
    pub evaluation_splits: Vec<String>,
}

/// Eagerly materialized benchmark rows with their immutable source identity.
pub struct ResolvedDataset {
    /// Rows indexed by native [`DatasetSource`] split.
    pub source: Box<dyn DatasetSource>,
    /// Canonical upstream source identity.
    pub identity: DatasetIdentity,
}

/// Resolves a canonical benchmark name to its rows and source identity.
#[async_trait(?Send)]
pub trait DatasetResolver {
    /// Build the dataset source backing canonical `benchmark`.
    async fn resolve(&self, benchmark: &str) -> Result<ResolvedDataset, AccuracyError>;
}
