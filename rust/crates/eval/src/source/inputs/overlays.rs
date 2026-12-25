// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ordered authored Compose payload acquisition, independent of source selection.

use std::path::{Path, PathBuf};

use crate::model::wire::import::HarborDatasetSourceLimits;
use crate::model::wire::task::topology::ComposeOverlay;

use crate::source::inputs::{InputError, InputFile, inventory, write_metadata};

pub(crate) const OVERLAYS_ROOT: &str = "compose-overlays";

pub(crate) fn overlay_path(ordinal: usize) -> String {
    format!("{OVERLAYS_ROOT}/{ordinal:08}.yaml")
}

/// Acquire every authored overlay once, preserving order and repeated paths.
/// The existing source bounds apply to aggregate overlay bytes and membership.
/// Source labels are ordinal bundle identities, never paths on the caller's host.
pub fn capture_compose_overlays(
    paths: &[PathBuf],
    limits: HarborDatasetSourceLimits,
) -> Result<Vec<ComposeOverlay>, InputError> {
    if paths.len() > limits.entries {
        return Err(InputError::Invalid("overlay entry bound"));
    }
    let mut total = 0_u64;
    paths
        .iter()
        .enumerate()
        .map(|(ordinal, path)| {
            let file = inventory::open_file(path)?;
            let length = file.metadata()?.len();
            total = total
                .checked_add(length)
                .filter(|total| *total <= limits.bytes)
                .ok_or(InputError::Invalid("overlay byte bound"))?;
            // Reuse the opened descriptor: replacing the author path cannot change
            // which inode is captured after admission.
            use std::io::Read as _;
            let mut bytes = Vec::new();
            file.take(length.saturating_add(1))
                .read_to_end(&mut bytes)?;
            if bytes.len() as u64 != length {
                return Err(InputError::Invalid("overlay length changed"));
            }
            Ok(ComposeOverlay {
                source: overlay_path(ordinal),
                bytes,
            })
        })
        .collect()
}

pub(crate) fn stage_overlays(
    root: &Path,
    overlays: &[ComposeOverlay],
    limits: HarborDatasetSourceLimits,
) -> Result<Vec<InputFile>, InputError> {
    if overlays.len() > limits.entries {
        return Err(InputError::Invalid("overlay entry bound"));
    }
    if !overlays.is_empty() {
        std::fs::create_dir(root.join(OVERLAYS_ROOT))?;
    }
    let mut total = 0_u64;
    overlays
        .iter()
        .enumerate()
        .map(|(ordinal, overlay)| {
            let path = overlay_path(ordinal);
            if overlay.source != path {
                return Err(InputError::Invalid("overlay source ordinal"));
            }
            total = total
                .checked_add(overlay.bytes.len() as u64)
                .filter(|total| *total <= limits.bytes)
                .ok_or(InputError::Invalid("overlay byte bound"))?;
            write_metadata(root, &path, &overlay.bytes)
        })
        .collect()
}
