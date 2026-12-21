// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Engine-side selected-output scratch over the prepared results root.
//!
//! [`PreparedResultsRoot`] owns the filesystem custody of the three private
//! scratch files; this module adopts them as the records crate's
//! [`SelectedOutputsScratch`].

use aiperf_core::fsio::results_root::PreparedResultsRoot;
use aiperf_results::records::selected_outputs::SelectedOutputsScratch;
use anyhow::Result;

/// Create the selected-output scratch below `root`: its three private files
/// ([`PreparedResultsRoot::selected_scratch_files`]) validated as empty,
/// distinct regular files.
pub fn selected_outputs_scratch(root: &PreparedResultsRoot) -> Result<SelectedOutputsScratch> {
    let [payload, index_a, index_b] = root.selected_scratch_files()?;
    SelectedOutputsScratch::new(payload, index_a, index_b)
}
