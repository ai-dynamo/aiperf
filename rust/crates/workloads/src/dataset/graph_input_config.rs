// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The graph-compiler input request: a dataset load plus root bounds.

use crate::dataset::LoadConfig;

/// Inputs supplied to one format-specific graph compiler.
pub struct GraphInputConfig {
    /// Resolved source, row bounds, fetcher, and format options.
    pub load: LoadConfig,
    /// Maximum complete root traces retained after full-program validation.
    pub root_limit: Option<usize>,
}
