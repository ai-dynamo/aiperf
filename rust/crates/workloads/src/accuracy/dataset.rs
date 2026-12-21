// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native, python-free accuracy dataset acquisition for AIPerf.
//!
//! Provides the [`HfDatasetResolver`] (Hub parquet → in-memory rows) and
//! [`CachedDatasetResolver`] (local JSON files → in-memory rows), both
//! implementing the [`crate::accuracy::benchmarks::DatasetResolver`] seam.

mod cached_resolver;
mod hf_source;
mod source_manifest;

pub use cached_resolver::CachedDatasetResolver;
pub use hf_source::HfDatasetResolver;
